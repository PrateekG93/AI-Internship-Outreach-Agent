"""
state.py
--------
Centralized AgentState definition for the AI Internship Outreach Agent.
Every node reads from and writes to this shared TypedDict.
Pydantic models enforce strict validation at each step.
"""

from __future__ import annotations
from typing import Annotated, Optional
from typing_extensions import TypedDict
from pydantic import BaseModel, Field, field_validator
import operator


# ── Pydantic schemas for structured LLM outputs ───────────────────────────────

class MatchResult(BaseModel):
    """Structured output from the Matcher Node."""
    match_score: int = Field(..., ge=0, le=100, description="Fit score 0-100")
    tech_stack: list[str] = Field(default_factory=list, description="Technologies found on the page")
    fit_justification: str = Field(..., description="Why the candidate fits or doesn't fit")
    matched_skills: list[str] = Field(default_factory=list, description="Candidate skills that align")
    suggested_angle: str = Field(..., description="Best angle for the cold email")

    @field_validator("match_score")
    @classmethod
    def clamp_score(cls, v: int) -> int:
        return max(0, min(100, v))


class EmailDraft(BaseModel):
    """Structured output from the Generator Node."""
    subject: str = Field(..., description="Email subject line, under 8 words")
    body: str = Field(..., description="Full email body, max 150 words")
    key_hook: str = Field(..., description="One sentence: what makes this non-generic")


class EvalResult(BaseModel):
    """Structured output from the Evaluator Node."""
    passed: bool = Field(..., description="True if email passes all checks")
    hallucination_detected: bool = Field(False)
    hallucinated_claims: list[str] = Field(default_factory=list)
    is_generic: bool = Field(False)
    generic_phrases_found: list[str] = Field(default_factory=list)
    critique: str = Field(..., description="Detailed feedback for rewrite if failed, else 'PASSED'")
    quality_score: int = Field(..., ge=0, le=100)


class HumanDecision(BaseModel):
    """Human-in-the-loop decision."""
    action: str = Field(..., pattern="^(send|edit|reject)$")
    edited_body: Optional[str] = Field(None, description="If action=edit, the edited email body")
    rejection_reason: Optional[str] = Field(None)


# ── Graph State (TypedDict) ────────────────────────────────────────────────────

class AgentState(TypedDict):
    # ── Inputs ──────────────────────────────────────────
    company_url: str
    company_name: str
    contact_email: str

    # ── Scraper outputs ─────────────────────────────────
    raw_markdown: str                   # cleaned website text

    # ── Matcher outputs ─────────────────────────────────
    match_score: int                    # 0-100
    tech_stack: list[str]
    fit_justification: str
    matched_skills: list[str]
    suggested_angle: str

    # ── Generator outputs ────────────────────────────────
    email_subject: str
    email_body: str
    email_key_hook: str

    # ── Evaluator outputs ────────────────────────────────
    eval_passed: bool
    eval_feedback: str                  # critique or "PASSED"
    eval_quality_score: int
    hallucinated_claims: list[str]

    # ── Control flow ─────────────────────────────────────
    loop_count: int                     # self-correction retries
    max_loops: int                      # hard cap (default 3)
    status: str                         # "running" | "dropped" | "approved" | "rejected"
    warning_flag: bool                  # True if hit max retries

    # ── Human decision ───────────────────────────────────
    human_action: Optional[str]         # "send" | "edit" | "reject"
    human_edited_body: Optional[str]

    # ── Resume context ───────────────────────────────────
    resume_text: str
    candidate_name: str
    candidate_email: str
