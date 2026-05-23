"""
resume_loader.py
----------------
Reads a resume PDF and extracts text + candidate metadata.
Powered by Groq (free tier).
"""

import os
import json
import pdfplumber
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

RESUME_CACHE = "data/resume_profile.json"

PARSE_SYSTEM = """Extract key info from this resume. Return ONLY valid JSON with NO markdown, 
no backticks, no explanation. Just the raw JSON object:
{
  "name": "Full Name",
  "email": "email@example.com",
  "skills": ["Python", "PyTorch"],
  "target_roles": ["ML Engineer Intern"],
  "summary": "2-3 sentence professional summary"
}"""


def extract_pdf_text(pdf_path: str) -> str:
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(
            f"\n❌ Resume not found at '{pdf_path}'\n"
            f"Copy your resume PDF to: {os.path.abspath(pdf_path)}\n"
        )
    pages = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            t = page.extract_text()
            if t:
                pages.append(t.strip())
    if not pages:
        raise ValueError("Could not extract text from the PDF. Is it a scanned image?")
    return "\n\n".join(pages)


def parse_candidate_info(resume_text: str) -> dict:
    # Use cache if available (avoids re-parsing every run)
    if os.path.exists(RESUME_CACHE):
        print("   (Using cached resume profile — delete data/resume_profile.json to re-parse)")
        with open(RESUME_CACHE) as f:
            return json.load(f)

    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "\n\n❌ GROQ_API_KEY not set!\n"
            "Run: export GROQ_API_KEY='gsk_...'\n"
            "Get your free key at: https://console.groq.com\n"
        )

    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        api_key=api_key,
        max_tokens=500,
        temperature=0.1,
    )
    messages = [
        SystemMessage(content=PARSE_SYSTEM),
        HumanMessage(content=f"Resume:\n{resume_text[:3000]}")
    ]
    resp = llm.invoke(messages)
    raw = resp.content.strip()

    # Strip markdown fences if Gemini adds them
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
        raw = raw.strip()
    if raw.endswith("```"):
        raw = raw[:-3].strip()

    try:
        profile = json.loads(raw)
    except Exception:
        # Fallback if parsing fails
        profile = {
            "name": "Candidate",
            "email": "",
            "skills": [],
            "target_roles": ["ML/AI Intern"],
            "summary": resume_text[:200]
        }

    os.makedirs("data", exist_ok=True)
    with open(RESUME_CACHE, "w") as f:
        json.dump(profile, f, indent=2)
    print(f"   Resume profile cached at {RESUME_CACHE}")

    return profile


def load_resume(pdf_path: str = "data/resume.pdf") -> tuple[str, dict]:
    """
    Returns (resume_text, candidate_profile).
    Call this once at startup — result flows into every AgentState.
    """
    text    = extract_pdf_text(pdf_path)
    profile = parse_candidate_info(text)
    return text, profile
