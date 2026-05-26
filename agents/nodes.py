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
    Ask for JSON directly and parse it into the Pydantic model.
    Injects the exact JSON schema so the LLM uses correct field names.
    Includes a field-alias normaliser to recover from common LLM naming drift.
    """
    # Build an explicit schema hint from the Pydantic model
    schema_props = schema.model_json_schema().get("properties", {})
    field_lines = []
    for field_name, info in schema_props.items():
        desc = info.get("description", "")
        ftype = info.get("type", "value")
        field_lines.append(f'  "{field_name}": <{ftype}>  // {desc}')
    schema_hint = "{\n" + "\n".join(field_lines) + "\n}"

    json_system = (
        system
        + f"\n\nRESPOND ONLY WITH VALID JSON matching EXACTLY this structure "
          f"(use these exact field names, no extras):\n{schema_hint}\n"
          "No markdown, no backticks, no explanation. Raw JSON only."
    )
    messages = [SystemMessage(content=json_system), HumanMessage(content=user)]

    response = llm.invoke(messages)
    raw = response.content.strip()

    # Robust JSON extraction: look for ```json ... ``` or just the outermost {...}
    import re
    match = re.search(r"```(?:json)?\s*(.*?)\s*```", raw, re.DOTALL)
    if match:
        json_str = match.group(1).strip()
    else:
        # Fallback: find the first { and the last }
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            json_str = match.group(0).strip()
        else:
            json_str = raw

    try:
        data = json.loads(json_str, strict=False)
    except json.JSONDecodeError as e:
        raise ValueError(f"Model returned invalid JSON: {e}\nRaw: {raw[:300]}")

    # ── Field-alias normaliser ──────────────────────────────────────────────
    # The LLM sometimes uses synonyms for field names. Map them to the real names.
    ALIASES: dict[str, list[str]] = {
        # MatchResult
        "tech_stack":        ["technologies", "technology_stack", "tech_used",
                               "languages", "programming_languages", "tools",
                               "frameworks", "stack"],
        "fit_justification": ["justification", "reasoning", "explanation",
                               "fit_reason", "rationale", "assessment"],
        "suggested_angle":   ["angle", "email_angle", "outreach_angle",
                               "suggested_email_angle", "approach"],
        "matched_skills":    ["matching_skills", "skills_matched",
                               "aligned_skills", "relevant_skills"],
        # EvalResult
        "hallucination_detected": ["hallucination", "has_hallucination"],
        "hallucinated_claims":    ["hallucinations", "false_claims", "fabrications"],
        "is_generic":             ["generic", "is_template", "uses_generic_language"],
        "generic_phrases_found":  ["generic_phrases", "banned_phrases", "flagged_phrases"],
        "quality_score":          ["score", "rating", "quality"],
        # EmailDraft
        "key_hook":               ["hook", "unique_hook", "differentiator", "hook_sentence"],
    }

    expected_keys = set(schema_props.keys())
    for canonical, aliases in ALIASES.items():
        if canonical not in data and canonical in expected_keys:
            for alias in aliases:
                if alias in data:
                    data[canonical] = data.pop(alias)
                    break

    # If tech_stack ended up as a dict of lists, flatten it
    if "tech_stack" in data and isinstance(data["tech_stack"], dict):
        flat = []
        for v in data["tech_stack"].values():
            if isinstance(v, list):
                flat.extend(str(x) for x in v)
            else:
                flat.append(str(v))
        data["tech_stack"] = flat

    try:
        return schema(**data)
    except Exception as e:
        raise ValueError(f"Pydantic validation failed: {e}\nData keys: {list(data.keys())}")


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
        
        # If site is a JS-heavy SPA, text might be empty. Try meta description fallback.
        if len(raw) < 50:
            meta = soup.find("meta", attrs={"name": "description"}) or soup.find("meta", attrs={"property": "og:description"})
            if meta and meta.get("content"):
                raw = meta.get("content").strip()
            else:
                raise ValueError("JavaScript required or blocked by Cloudflare (extracted 0 chars)")
                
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
- The key_hook must be verifiable from the company's website text

{style_memory}"""

def _get_style_examples(limit: int = 3) -> str:
    """Fetch the most recently human-edited emails to use as Few-Shot examples."""
    db_path = "output/outreach_log.db"
    if not os.path.exists(db_path):
        return ""
    try:
        conn = sqlite3.connect(db_path)
        rows = conn.execute(
            "SELECT email_body FROM outreach_log WHERE human_action = 'edit' ORDER BY id DESC LIMIT ?", 
            (limit,)
        ).fetchall()
        conn.close()
        
        if not rows:
            return ""
            
        examples = "\n\n".join([f"Example {i+1}:\n{r[0]}" for i, r in enumerate(rows)])
        return f"""STYLE MEMORY (LEARN FROM THESE EXAMPLES):
The user has previously manually edited emails to match their preferred tone. 
Study the examples below and mimic their conciseness, tone, and exact structure for the new email:
{examples}"""
    except Exception as e:
        print(f"[GENERATOR] ℹ️  Could not load style memory: {e}")
        return ""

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

    style_memory = _get_style_examples()
    system_prompt = GENERATOR_SYSTEM.replace("{style_memory}", style_memory)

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
        result: EmailDraft = call_structured(llm, system_prompt, user_prompt, EmailDraft)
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

        # Combine rule-based and model-detected generic phrases for logging
        all_generic = list(set(generic_found + result.generic_phrases_found))

        # Hard override: hallucinations are always a hard fail regardless of model's passed field
        hallucination_fail = result.hallucination_detected and bool(result.hallucinated_claims)

        # Generic phrases: only fail if BOTH local rules AND the model agree it's generic.
        # This prevents spurious local phrase matches from killing a high-quality email.
        generic_fail = bool(generic_found) and result.is_generic

        # Weak ending is a hard rule (local only)
        weak_ending_fail = weak_ending

        # Quality gate: model must score >= 75 AND its own passed=True
        quality_ok = result.quality_score >= 75 and result.passed

        passed = quality_ok and not hallucination_fail and not generic_fail and not weak_ending_fail

        status_str = "✅ PASSED" if passed else "❌ FAILED"
        print(f"[EVALUATOR] {status_str} (quality: {result.quality_score}/100)")
        if hallucination_fail:
            print(f"[EVALUATOR] Hallucinations: {result.hallucinated_claims}")
        if all_generic:
            print(f"[EVALUATOR] Generic phrases detected: {all_generic} | model flagged: {result.is_generic}")

        # Build detailed feedback if it failed
        feedback = "PASSED"
        if not passed:
            reasons = []
            if not result.passed: reasons.append(f"Model critique: {result.critique}")
            if hallucination_fail: reasons.append(f"Hallucinations: {result.hallucinated_claims}")
            if generic_fail: reasons.append(f"Generic phrases used: {generic_found}")
            if weak_ending_fail: reasons.append("Weak ending detected. End with a single, direct, confident ask (e.g. 'Are you available for a 15-min call next Tuesday?'). Avoid 'I would like to' or 'I'd like to discuss'.")
            
            # If for some reason reasons is empty (e.g. quality score < 75)
            if not reasons and not quality_ok:
                reasons.append(f"Quality score too low ({result.quality_score}/100)")
            
            feedback = "\n- ".join(["Fix these issues:"] + reasons)

        new_loop = loop + (0 if passed else 1)
        return {
            "eval_passed":         passed,
            "eval_feedback":       feedback,
            "eval_quality_score":  result.quality_score,
            "hallucinated_claims": result.hallucinated_claims,
            "loop_count":          new_loop,
            "warning_flag":        (new_loop >= state.get("max_loops", 3)) and not passed,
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

    Credential resolution order (first match wins):
      1. GOOGLE_CREDENTIALS_JSON env var — raw JSON string (ideal for Railway)
      2. GOOGLE_CREDENTIALS_PATH env var — path to credentials file
      3. config/settings.json file — legacy local config
    """
    import gspread
    from google.oauth2.service_account import Credentials

    scopes = [
        "https://spreadsheets.google.com/feeds",
        "https://www.googleapis.com/auth/drive",
    ]

    # ── Resolve sheet ID ──────────────────────────────────────────────────────
    sheet_id = os.environ.get("GOOGLE_SHEET_ID", "")

    # ── Resolve credentials ───────────────────────────────────────────────────
    creds = None

    # Strategy 1: raw JSON in env var (Railway / any CI)
    creds_json_str = os.environ.get("GOOGLE_CREDENTIALS_JSON", "")
    if creds_json_str:
        try:
            info = json.loads(creds_json_str)
            creds = Credentials.from_service_account_info(info, scopes=scopes)
        except Exception:
            pass

    # Strategy 2: path in env var
    if creds is None:
        creds_path = os.environ.get("GOOGLE_CREDENTIALS_PATH", "")
        if creds_path and os.path.exists(creds_path):
            creds = Credentials.from_service_account_file(creds_path, scopes=scopes)

    # Strategy 3: legacy config/settings.json
    if creds is None or not sheet_id:
        settings_path = "config/settings.json"
        if os.path.exists(settings_path):
            try:
                with open(settings_path) as f:
                    settings = json.load(f)
                if not sheet_id:
                    sheet_id = settings.get("google_sheet_id", "")
                if creds is None:
                    fallback_path = settings.get("credentials_path", "")
                    if fallback_path and os.path.exists(fallback_path):
                        creds = Credentials.from_service_account_file(fallback_path, scopes=scopes)
            except Exception:
                pass

    # ── Bail out if still unconfigured ────────────────────────────────────────
    if not sheet_id or "YOUR_SHEET_ID" in sheet_id or creds is None:
        return  # not configured, skip silently

    try:
        client = gspread.authorize(creds)
        sheet  = client.open_by_key(sheet_id)

        try:
            ws = sheet.worksheet("Outreach Tracker")
        except Exception:
            ws = sheet.add_worksheet("Outreach Tracker", rows=500, cols=15)
            ws.append_row([
                "Timestamp", "Company", "Contact Email", "Match Score",
                "Email Evaluation Score", "Subject", "Status", "Human Action",
                "Loop Count", "Needs Human Review", "Key Hook", "Hallucinations", "Email Body"
            ])

        needs_review = "Yes" if state.get("warning_flag", False) else "No"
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
            needs_review,
            state.get("email_key_hook", ""),
            json.dumps(state.get("hallucinated_claims", [])),
            state.get("email_body", "")
        ])
        print("[PERSIST] ✅ Also synced to Google Sheets")

    except Exception as e:
        print(f"[PERSIST] ℹ️  Google Sheets sync skipped: {e}")
