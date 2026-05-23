"""
nodes.py
--------
All LangGraph node functions for the AI Internship Outreach Agent.
Powered by Groq (free tier).
"""

from __future__ import annotations
import json
import os
import re
import sqlite3
from datetime import datetime
from typing import Any

import requests
from bs4 import BeautifulSoup
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt

from agents.state import AgentState, MatchResult, EmailDraft, EvalResult


# ── LLM client ────────────────────────────────────────────────────────────────

def get_llm(max_tokens: int = 1000) -> ChatGroq:
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "\n\n❌ GROQ_API_KEY not set!\n"
            "Run: export GROQ_API_KEY='gsk_...'\n"
            "Get your free key at: https://console.groq.com\n"
        )
    return ChatGroq(
        model="llama-3.3-70b-versatile",
        api_key=api_key,
        max_tokens=max_tokens,
        temperature=0.3,
    )


def call_structured(llm, system: str, user: str, schema: type) -> Any:
    """
    Instead of forcing tool_use (which Groq struggles with),
    ask for JSON directly and parse it into the Pydantic model.
    """
    json_system = system + "\n\nRESPOND ONLY WITH VALID JSON. No markdown, no backticks, no explanation. Raw JSON only."
    messages = [SystemMessage(content=json_system), HumanMessage(content=user)]
    
    response = llm.invoke(messages)
    raw = response.content.strip()
    
    # Strip markdown fences if model adds them anyway
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
        raw = raw.strip()
    if raw.endswith("```"):
        raw = raw[:-3].strip()
    
    try:
        data = json.loads(raw)
        return schema(**data)       # validates with Pydantic
    except json.JSONDecodeError as e:
        raise ValueError(f"Model returned invalid JSON: {e}\nRaw: {raw[:200]}")
    except Exception as e:
        raise ValueError(f"Pydantic validation failed: {e}")


# ══════════════════════════════════════════════════════════════════════════════
# NODE 1 — SCRAPER
# ══════════════════════════════════════════════════════════════════════════════

SCRAPE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}

def scrape_node(state: AgentState) -> dict:
    url = state["company_url"]
    print(f"\n[SCRAPER] Fetching: {url}")
    try:
        resp = requests.get(url, headers=SCRAPE_HEADERS, timeout=12)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "head",
                         "meta", "noscript", "iframe", "svg"]):
            tag.decompose()
        raw = soup.get_text(separator="\n", strip=True)
        raw = re.sub(r"\n{3,}", "\n\n", raw).strip()
        raw = raw[:5000]
        print(f"[SCRAPER] ✅ Extracted {len(raw)} chars")
        return {"raw_markdown": raw, "status": "running"}
    except Exception as e:
        print(f"[SCRAPER] ⚠️  Failed: {e}")
        return {"raw_markdown": f"SCRAPE_FAILED: {str(e)}", "status": "running"}


# ══════════════════════════════════════════════════════════════════════════════
# NODE 2 — MATCHER
# ══════════════════════════════════════════════════════════════════════════════

MATCH_SYSTEM = """You are a technical recruiter scoring a candidate's fit for a company.

Given the candidate's resume and the company's website content, return a structured match assessment.
Be specific and honest.

Scoring guide:
  80-100 : Strong match — direct skill + domain alignment
  60-79  : Good match — clear overlap, natural internship fit
  40-59  : Weak match — adjacent domain, limited overlap
  0-39   : Poor match — different domain, no meaningful alignment"""

def match_node(state: AgentState) -> dict:
    print(f"\n[MATCHER] Scoring fit for {state.get('company_name')}...")
    raw = state.get("raw_markdown", "")
    if raw.startswith("SCRAPE_FAILED"):
        print("[MATCHER] Scrape failed, assigning score 0")
        return {
            "match_score": 0, "tech_stack": [],
            "fit_justification": "Could not scrape website",
            "matched_skills": [], "suggested_angle": "",
        }
    llm = get_llm(max_tokens=800)
    user_prompt = f"""Candidate Resume:
{state['resume_text'][:3000]}

Company Website Content:
{raw[:3000]}

Company Name: {state.get('company_name', 'Unknown')}

Score the match and extract the tech stack."""
    try:
        result: MatchResult = call_structured(llm, MATCH_SYSTEM, user_prompt, MatchResult)
        print(f"[MATCHER] Score: {result.match_score}/100")
        print(f"[MATCHER] {result.fit_justification[:100]}...")
        return {
            "match_score":       result.match_score,
            "tech_stack":        result.tech_stack,
            "fit_justification": result.fit_justification,
            "matched_skills":    result.matched_skills,
            "suggested_angle":   result.suggested_angle,
        }
    except Exception as e:
        print(f"[MATCHER] ⚠️  Error: {e}")
        return {
            "match_score": 0, "tech_stack": [],
            "fit_justification": str(e),
            "matched_skills": [], "suggested_angle": "",
        }


# ══════════════════════════════════════════════════════════════════════════════
# NODE 3 — DROP
# ══════════════════════════════════════════════════════════════════════════════

def drop_node(state: AgentState) -> dict:
    score = state.get("match_score", 0)
    name  = state.get("company_name", "Unknown")
    print(f"\n[ROUTER] ❌ Dropping {name} — score {score}/100 is below threshold of 70")
    return {"status": "dropped"}


# ══════════════════════════════════════════════════════════════════════════════
# NODE 4 — GENERATOR
# ══════════════════════════════════════════════════════════════════════════════

GENERATOR_SYSTEM = """You are an expert cold email writer for tech internship outreach.

Rules (non-negotiable):
- Subject line: specific, under 8 words, no clickbait
- Body: exactly 3 paragraphs, total 100-150 words
  Para 1: Connect to ONE specific thing from the company's actual work
  Para 2: ONE concrete skill or project of yours that directly maps to their stack
  Para 3: A single clear ask (15-min call, portfolio review, etc.)
- NEVER use: "I am passionate about", "I came across", "I believe I would be a great fit",
  "I am a quick learner", "team player", "motivated", "excited to", "I would love to"
- Sign off with candidate name only
- The key_hook must be verifiable from the company's website text"""

def generate_node(state: AgentState) -> dict:
    loop = state.get("loop_count", 0)
    print(f"\n[GENERATOR] Writing email (attempt {loop + 1})...")

    feedback_section = ""
    if loop > 0 and state.get("eval_feedback"):
        feedback_section = f"""
PREVIOUS ATTEMPT FAILED EVALUATION.
Critique to fix in this rewrite:
{state['eval_feedback']}

Fix ALL flagged issues. Do not repeat the same mistakes."""

    llm = get_llm(max_tokens=700)
    user_prompt = f"""Write a cold internship email using this context.

Candidate:
- Name: {state['candidate_name']}
- Resume highlights: {state['resume_text'][:1500]}
- Matched skills: {', '.join(state.get('matched_skills', []))}
- Suggested email angle: {state.get('suggested_angle', '')}

Company:
- Name: {state.get('company_name')}
- What they work on (from their site): {state.get('raw_markdown', '')[:1500]}
- Their tech stack: {', '.join(state.get('tech_stack', []))}
- Fit justification: {state.get('fit_justification', '')}
{feedback_section}

Generate the email now. Be specific. Be human."""

    try:
        result: EmailDraft = call_structured(llm, GENERATOR_SYSTEM, user_prompt, EmailDraft)
        print(f"[GENERATOR] Subject: \"{result.subject}\"")
        print(f"[GENERATOR] Hook   : {result.key_hook}")
        return {
            "email_subject":  result.subject,
            "email_body":     result.body,
            "email_key_hook": result.key_hook,
        }
    except Exception as e:
        print(f"[GENERATOR] ⚠️  Error: {e}")
        return {
            "email_subject":  "Internship Inquiry",
            "email_body":     f"Generation failed: {e}",
            "email_key_hook": "",
        }


# ══════════════════════════════════════════════════════════════════════════════
# NODE 5 — EVALUATOR
# ══════════════════════════════════════════════════════════════════════════════

EVAL_SYSTEM = """You are a strict quality-control evaluator for cold outreach emails.

Check the email against these constraints:

1. HALLUCINATION CHECK: Does the email mention any specific product, tool, feature,
   technology, or fact NOT present in the company's website text?
   If yes: hallucination_detected = true, list the specific claims.

2. GENERIC CHECK: Does the email use placeholder language that could be sent to ANY company?
   Flag: "passionate about", "came across", "great fit", "quick learner",
   "motivated", "excited to", "I would love to", "team player"

3. QUALITY SCORE: Rate 0-100 based on specificity, conciseness, professionalism.

passed = true ONLY if: hallucination_detected=false AND is_generic=false AND quality_score >= 70"""

GENERIC_PHRASES = [
    "passionate about", "came across", "great fit", "quick learner",
    "team player", "motivated", "excited to", "i would love to",
    "i am writing to", "please find", "look forward to hearing",
    "thank you for your time"
]

WEAK_ENDINGS = ["i'd like to discuss", "i would like to", "please consider"]

def evaluate_node(state: AgentState) -> dict:
    loop = state.get("loop_count", 0)
    print(f"\n[EVALUATOR] Checking email (attempt {loop + 1})...")

    email_body = state.get("email_body", "")
    body_lower = email_body.lower()
    generic_found = [p for p in GENERIC_PHRASES if p in body_lower]
    weak_ending = any(p in body_lower for p in WEAK_ENDINGS)

    llm = get_llm(max_tokens=500)
    user_prompt = f"""Company website content (ground truth):
{state.get('raw_markdown', '')[:2500]}

Email to evaluate:
Subject: {state.get('email_subject', '')}
{email_body}

Generic phrases already detected by rule: {generic_found}

Run the full evaluation now."""

    try:
        result: EvalResult = call_structured(llm, EVAL_SYSTEM, user_prompt, EvalResult)
        all_generic = list(set(generic_found + result.generic_phrases_found))
        passed = (
            not result.hallucination_detected
            and not bool(all_generic)
            and not weak_ending
            and result.quality_score >= 75
        )
        status_str = "✅ PASSED" if passed else "❌ FAILED"
        print(f"[EVALUATOR] {status_str} (quality: {result.quality_score}/100)")
        if result.hallucinated_claims:
            print(f"[EVALUATOR] Hallucinations: {result.hallucinated_claims}")
        if all_generic:
            print(f"[EVALUATOR] Generic phrases: {all_generic}")

        new_loop = loop + (0 if passed else 1)
        return {
            "eval_passed":         passed,
            "eval_feedback":       "PASSED" if passed else result.critique,
            "eval_quality_score":  result.quality_score,
            "hallucinated_claims": result.hallucinated_claims,
            "loop_count":          new_loop,
            "warning_flag":        new_loop >= state.get("max_loops", 3),
        }
    except Exception as e:
        print(f"[EVALUATOR] ⚠️  Error: {e}")
        return {
            "eval_passed": False,
            "eval_feedback": f"Evaluation error: {e}",
            "eval_quality_score": 0,
            "hallucinated_claims": [],
            "loop_count": loop + 1,
            "warning_flag": False,
        }


# ══════════════════════════════════════════════════════════════════════════════
# NODE 6 — HUMAN-IN-THE-LOOP
# ══════════════════════════════════════════════════════════════════════════════

def human_loop_node(state: AgentState) -> dict:
    warning = ""
    if state.get("warning_flag"):
        warning = (
            f"\n⚠️  WARNING: Email failed evaluation {state.get('max_loops', 3)} times. "
            f"Last critique: {state.get('eval_feedback', '')}\n"
        )
    hallucination_note = ""
    if state.get("hallucinated_claims"):
        hallucination_note = f"\n🔴 Possible hallucinations: {state['hallucinated_claims']}\n"

    payload = {
        "company":       state.get("company_name"),
        "contact_email": state.get("contact_email"),
        "match_score":   state.get("match_score"),
        "quality_score": state.get("eval_quality_score"),
        "subject":       state.get("email_subject"),
        "body":          state.get("email_body"),
        "key_hook":      state.get("email_key_hook"),
        "warning":       warning,
        "hallucinations":hallucination_note,
        "instructions":  "Respond with: send | edit:<new email body> | reject:<reason>",
    }

    print("\n" + "═" * 60)
    print("  HUMAN REVIEW REQUIRED")
    print("═" * 60)
    print(f"  Company      : {payload['company']}")
    print(f"  To           : {payload['contact_email']}")
    print(f"  Match score  : {payload['match_score']}/100")
    print(f"  Quality score: {payload['quality_score']}/100")
    if warning:          print(warning)
    if hallucination_note: print(hallucination_note)
    print(f"\n  Subject: {payload['subject']}")
    print(f"\n{payload['body']}")
    print("\n" + "─" * 60)
    print("  Actions: [send] [edit:<new body>] [reject:<reason>]")
    print("═" * 60 + "\n")

    decision = interrupt(payload)
    decision_str = str(decision).strip().lower()

    if decision_str == "send":
        return {"human_action": "send", "status": "approved"}
    elif decision_str.startswith("edit:"):
        edited = decision_str[5:].strip()
        return {"human_action": "edit", "human_edited_body": edited,
                "email_body": edited, "status": "approved"}
    elif decision_str.startswith("reject:"):
        reason = decision_str[7:].strip()
        return {"human_action": "reject", "eval_feedback": f"Rejected: {reason}",
                "status": "rejected"}
    else:
        return {"human_action": "send", "status": "approved"}


# ══════════════════════════════════════════════════════════════════════════════
# NODE 7 — PERSISTENCE (SQLite + optional Google Sheets)
# ══════════════════════════════════════════════════════════════════════════════

DB_PATH = "output/outreach_log.db"

def _ensure_db():
    os.makedirs("output", exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS outreach_log (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp       TEXT,
            company_name    TEXT,
            company_url     TEXT,
            contact_email   TEXT,
            match_score     INTEGER,
            quality_score   INTEGER,
            email_subject   TEXT,
            email_body      TEXT,
            key_hook        TEXT,
            human_action    TEXT,
            status          TEXT,
            loop_count      INTEGER,
            warning_flag    INTEGER,
            hallucinations  TEXT
        )
    """)
    conn.commit()
    conn.close()

def persist_node(state: AgentState) -> dict:
    print(f"\n[PERSIST] Saving record for {state.get('company_name')}...")
    _ensure_db()
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        INSERT INTO outreach_log (
            timestamp, company_name, company_url, contact_email,
            match_score, quality_score, email_subject, email_body,
            key_hook, human_action, status, loop_count,
            warning_flag, hallucinations
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        datetime.utcnow().isoformat(),
        state.get("company_name", ""),
        state.get("company_url", ""),
        state.get("contact_email", ""),
        state.get("match_score", 0),
        state.get("eval_quality_score", 0),
        state.get("email_subject", ""),
        state.get("email_body", ""),
        state.get("email_key_hook", ""),
        state.get("human_action", ""),
        state.get("status", ""),
        state.get("loop_count", 0),
        int(state.get("warning_flag", False)),
        json.dumps(state.get("hallucinated_claims", [])),
    ))
    conn.commit()
    conn.close()

    # ── Optional: sync to Google Sheets ──────────────────────────────────────
    _try_sync_to_sheets(state)

    print(f"[PERSIST] ✅ Saved → {DB_PATH}")
    print(f"[PERSIST] Status: {state.get('status')} | Action: {state.get('human_action')}")
    return {}


def _try_sync_to_sheets(state: AgentState):
    """
    Syncs the record to Google Sheets if credentials are configured.
    Silently skips if not configured — SQLite always works regardless.
    """
    settings_path = "config/settings.json"
    if not os.path.exists(settings_path):
        return

    try:
        import json as _json
        with open(settings_path) as f:
            settings = _json.load(f)

        sheet_id   = settings.get("google_sheet_id", "")
        creds_path = settings.get("credentials_path", "")

        if "YOUR_SHEET_ID" in sheet_id or not os.path.exists(creds_path):
            return  # not configured yet, skip silently

        import gspread
        from google.oauth2.service_account import Credentials

        scopes = [
            "https://spreadsheets.google.com/feeds",
            "https://www.googleapis.com/auth/drive"
        ]
        creds     = Credentials.from_service_account_file(creds_path, scopes=scopes)
        client    = gspread.authorize(creds)
        sheet     = client.open_by_key(sheet_id)

        try:
            ws = sheet.worksheet("Outreach Tracker")
        except Exception:
            ws = sheet.add_worksheet("Outreach Tracker", rows=500, cols=15)
            ws.append_row([
                "Timestamp", "Company", "Contact Email", "Match Score",
                "Quality Score", "Subject", "Status", "Human Action",
                "Loop Count", "Warning", "Key Hook", "Hallucinations"
            ])

        ws.append_row([
            datetime.utcnow().isoformat(),
            state.get("company_name", ""),
            state.get("contact_email", ""),
            state.get("match_score", 0),
            state.get("eval_quality_score", 0),
            state.get("email_subject", ""),
            state.get("status", ""),
            state.get("human_action", ""),
            state.get("loop_count", 0),
            str(state.get("warning_flag", False)),
            state.get("email_key_hook", ""),
            json.dumps(state.get("hallucinated_claims", [])),
        ])
        print("[PERSIST] ✅ Also synced to Google Sheets")

    except Exception as e:
        print(f"[PERSIST] ℹ️  Google Sheets sync skipped: {e}")
