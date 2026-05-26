"""
web/app.py
----------
FastAPI web layer for the AI Internship Outreach Agent.

Routes:
  GET  /              → SPA dashboard (serves index.html)
  POST /api/run       → Start pipeline for a company
  GET  /api/stream/{run_id}  → SSE log stream
  POST /api/decide/{run_id}  → Submit human decision (send/edit/reject)
  GET  /api/status/{run_id}  → Current run state snapshot
  GET  /api/history   → All SQLite rows as JSON
  GET  /api/health    → Health check
"""

from __future__ import annotations

import asyncio
import json
import os
import queue
import sqlite3
import sys
import threading
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
load_dotenv()

# ── FastAPI imports ────────────────────────────────────────────────────────────
from fastapi import FastAPI, HTTPException, File, Form, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse
import tempfile

# Add project root to path so we can import agents.*
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from agents.pipeline import compile_graph
from agents.resume_loader import load_resume
from langgraph.types import Command

# ── Paths ──────────────────────────────────────────────────────────────────────
STATIC_DIR = Path(__file__).parent / "static"
DB_PATH    = ROOT / "output" / "outreach_log.db"
RESUME_PATH = ROOT / "data" / "resume.pdf"

# ── Run registry ───────────────────────────────────────────────────────────────
# run_id → RunContext
_runs: dict[str, "RunContext"] = {}
_runs_lock = threading.Lock()

# Pre-compiled graph (shared across runs — each run gets its own thread_id)
_graph = None
_resume_text: str = ""
_candidate_name: str = "Candidate"
_candidate_email: str = ""


class RunContext:
    """Holds the state and log queue for a single pipeline run."""

    def __init__(self, run_id: str, company_url: str, company_name: str, contact_email: str, resume_text: str, candidate_name: str, candidate_email: str):
        self.run_id        = run_id
        self.company_url   = company_url
        self.company_name  = company_name
        self.contact_email = contact_email
        self.resume_text   = resume_text
        self.candidate_name = candidate_name
        self.candidate_email = candidate_email
        self.thread_id     = run_id          # LangGraph checkpoint key
        self.config        = {"configurable": {"thread_id": run_id}}

        self.log_queue:  queue.Queue[str | None] = queue.Queue()
        self.review_event = threading.Event()   # set when human node is pending
        self.done_event   = threading.Event()   # set when pipeline finishes
        self.decision_holder: list[str] = []    # [0] = decision string when ready

        self.status: str = "starting"           # starting | running | review | done | error
        self.review_payload: dict = {}          # email info for the browser review UI
        self.final_status: str = ""


# ── Startup ────────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    global _graph, _resume_text, _candidate_name, _candidate_email
    os.makedirs(ROOT / "output", exist_ok=True)
    _graph = compile_graph()
    if RESUME_PATH.exists():
        _resume_text, profile = load_resume(str(RESUME_PATH))
        _candidate_name  = profile.get("name", "Candidate")
        _candidate_email = profile.get("email", "")
    print(f"[WEB] ✅ Graph compiled. Resume: {_candidate_name}")
    yield


app = FastAPI(title="AI Outreach Agent", lifespan=lifespan)


# ── SSE log capture ────────────────────────────────────────────────────────────

class _LogCapture:
    """Redirects stdout writes to a run's log queue."""
    def __init__(self, ctx: RunContext, original):
        self._ctx      = ctx
        self._original = original

    def write(self, text: str):
        self._original.write(text)
        self._original.flush()
        if text.strip():
            self._ctx.log_queue.put(text.rstrip())

    def flush(self):
        self._original.flush()


# ── Pipeline thread ────────────────────────────────────────────────────────────

def _run_pipeline(ctx: RunContext):
    """Runs the full pipeline in a background thread."""
    from agents.nodes import scrape_node  # noqa — ensures env is loaded

    initial_state = {
        "company_url":        ctx.company_url,
        "company_name":       ctx.company_name,
        "contact_email":      ctx.contact_email,
        "raw_markdown":       "",
        "match_score":        0,
        "tech_stack":         [],
        "fit_justification":  "",
        "matched_skills":     [],
        "suggested_angle":    "",
        "email_subject":      "",
        "email_body":         "",
        "email_key_hook":     "",
        "eval_passed":        False,
        "eval_feedback":      "",
        "eval_quality_score": 0,
        "hallucinated_claims": [],
        "loop_count":         0,
        "max_loops":          3,
        "status":             "running",
        "warning_flag":       False,
        "human_action":       None,
        "human_edited_body":  None,
        "resume_text":        ctx.resume_text,
        "candidate_name":     ctx.candidate_name,
        "candidate_email":    ctx.candidate_email,
    }

    original_stdout = sys.stdout
    sys.stdout = _LogCapture(ctx, original_stdout)

    try:
        ctx.status = "running"
        ctx.log_queue.put(f"[WEB] 🚀 Starting pipeline for {ctx.company_name}")

        # Phase 1: run until interrupt (human review gate)
        _graph.invoke(initial_state, config=ctx.config)

        graph_state = _graph.get_state(ctx.config)

        if not graph_state.next:
            # Pipeline ended without human review (dropped or error)
            vals = graph_state.values
            ctx.final_status = vals.get("status", "done")
            ctx.log_queue.put(f"[WEB] ⤵ Pipeline ended: {ctx.final_status}")
            ctx.status = "done"
            ctx.done_event.set()
            ctx.log_queue.put(None)   # sentinel: stream complete
            return

        # Phase 2: signal browser that review is ready
        vals = graph_state.values
        ctx.review_payload = {
            "company":       vals.get("company_name"),
            "contact_email": vals.get("contact_email"),
            "match_score":   vals.get("match_score"),
            "quality_score": vals.get("eval_quality_score"),
            "subject":       vals.get("email_subject"),
            "body":          vals.get("email_body"),
            "key_hook":      vals.get("email_key_hook"),
            "warning_flag":  vals.get("warning_flag", False),
            "hallucinations": vals.get("hallucinated_claims", []),
        }
        ctx.status = "review"
        ctx.log_queue.put("__REVIEW_READY__")   # special signal to SSE stream
        ctx.log_queue.put(f"[WEB] ⏸  Waiting for human decision...")

        # Phase 3: block until browser sends a decision
        ctx.review_event.wait()
        decision = ctx.decision_holder[0]
        ctx.log_queue.put(f"[WEB] ▶  Resuming with decision: {decision[:30]}...")

        ctx.status = "running"
        _graph.invoke(Command(resume=decision), config=ctx.config)

        final = _graph.get_state(ctx.config)
        ctx.final_status = final.values.get("status", "done")
        ctx.status = "done"
        ctx.log_queue.put(f"[WEB] ✅ Pipeline complete: {ctx.final_status}")

    except Exception as e:
        ctx.status = "error"
        ctx.log_queue.put(f"[WEB] ❌ Error: {e}")
        ctx.final_status = "error"

    finally:
        sys.stdout = original_stdout
        ctx.done_event.set()
        ctx.log_queue.put(None)   # sentinel


# ── Request / Response models ──────────────────────────────────────────────────

class DecideRequest(BaseModel):
    decision: str   # "send" | "edit:<body>" | "reject:<reason>"


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.get("/api/health")
def health():
    return {"status": "ok", "candidate": _candidate_name}


@app.post("/api/run")
async def start_run(
    company_url: str = Form(...),
    company_name: str = Form("Unknown"),
    contact_email: str = Form(""),
    resume_file: Optional[UploadFile] = File(None)
):
    """Start a pipeline run in a background thread. Accepts optional resume PDF."""
    run_id = str(uuid.uuid4())
    
    # Handle custom resume if uploaded
    req_resume_text = _resume_text
    req_candidate_name = _candidate_name
    req_candidate_email = _candidate_email
    
    if resume_file and resume_file.filename.endswith(".pdf"):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            content = await resume_file.read()
            tmp.write(content)
            tmp_path = tmp.name
        try:
            r_text, profile = load_resume(tmp_path)
            req_resume_text = r_text
            req_candidate_name = profile.get("name", "Candidate")
            req_candidate_email = profile.get("email", "")
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    ctx = RunContext(
        run_id=run_id,
        company_url=company_url,
        company_name=company_name,
        contact_email=contact_email,
        resume_text=req_resume_text,
        candidate_name=req_candidate_name,
        candidate_email=req_candidate_email,
    )
    with _runs_lock:
        _runs[run_id] = ctx

    t = threading.Thread(target=_run_pipeline, args=(ctx,), daemon=True)
    t.start()

    return {"run_id": run_id}


@app.get("/api/stream/{run_id}")
async def stream_logs(run_id: str):
    """SSE endpoint: streams log lines as they are produced by the pipeline thread."""
    with _runs_lock:
        ctx = _runs.get(run_id)
    if ctx is None:
        raise HTTPException(404, "Run not found")

    async def generator():
        loop = asyncio.get_event_loop()
        while True:
            # Poll the queue without blocking the event loop
            try:
                line = await loop.run_in_executor(None, ctx.log_queue.get, True, 0.3)
            except queue.Empty:
                yield {"event": "ping", "data": ""}
                continue

            if line is None:
                # sentinel — stream is done
                yield {"event": "done", "data": json.dumps({"status": ctx.final_status})}
                break
            elif line == "__REVIEW_READY__":
                yield {"event": "review_ready", "data": json.dumps(ctx.review_payload)}
            else:
                yield {"event": "log", "data": line}

    return EventSourceResponse(generator())


@app.get("/api/status/{run_id}")
def get_status(run_id: str):
    with _runs_lock:
        ctx = _runs.get(run_id)
    if ctx is None:
        raise HTTPException(404, "Run not found")
    return {
        "run_id":        ctx.run_id,
        "status":        ctx.status,
        "final_status":  ctx.final_status,
        "review_payload": ctx.review_payload if ctx.status == "review" else {},
    }


@app.post("/api/decide/{run_id}")
def submit_decision(run_id: str, body: DecideRequest):
    """Receive human decision from browser and resume the pipeline thread."""
    with _runs_lock:
        ctx = _runs.get(run_id)
    if ctx is None:
        raise HTTPException(404, "Run not found")
    if ctx.status != "review":
        raise HTTPException(400, f"Run is not in review state (current: {ctx.status})")

    ctx.decision_holder.append(body.decision)
    ctx.review_event.set()
    return {"ok": True}


@app.get("/api/history")
def get_history():
    """Return all persisted outreach records from SQLite."""
    if not DB_PATH.exists():
        return []
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT * FROM outreach_log ORDER BY id DESC LIMIT 200"
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


# ── Static files & SPA catch-all ───────────────────────────────────────────────

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
@app.get("/{full_path:path}", response_class=HTMLResponse)
def serve_spa(full_path: str = ""):
    index = STATIC_DIR / "index.html"
    if not index.exists():
        return HTMLResponse("<h1>UI not found</h1>", status_code=404)
    return HTMLResponse(index.read_text())
