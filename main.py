"""
main.py
-------
Entry point for the AI Internship Outreach Agent (LangGraph edition).

Usage:
  # Single company
  python main.py --url https://cohere.com --name "Cohere" --email careers@cohere.com

  # Batch from CSV (runs pipeline for each company sequentially)
  python main.py --batch data/startups.csv

  # Skip resume parse (use cached profile)
  python main.py --batch data/startups.csv --use-cache
"""

import argparse
import csv
import json
import os
import sys
import uuid

# Load .env file automatically — must be before other imports that use env vars
from dotenv import load_dotenv
load_dotenv()   # reads .env and sets os.environ

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import print as rprint
from langgraph.types import Command

from agents.pipeline import compile_graph
from agents.resume_loader import load_resume

console = Console()

BANNER = """
[bold cyan]╔══════════════════════════════════════════════════════╗
║    AI Internship Outreach Agent  ·  LangGraph v1     ║
║  Scrape → Match → Generate → Evaluate → Human → Log ║
╚══════════════════════════════════════════════════════╝[/bold cyan]
"""


# ── State initialiser ─────────────────────────────────────────────────────────

def make_initial_state(
    company_url: str,
    company_name: str,
    contact_email: str,
    resume_text: str,
    candidate_name: str,
    candidate_email: str,
) -> dict:
    return {
        "company_url":       company_url,
        "company_name":      company_name,
        "contact_email":     contact_email,
        "raw_markdown":      "",
        "match_score":       0,
        "tech_stack":        [],
        "fit_justification": "",
        "matched_skills":    [],
        "suggested_angle":   "",
        "email_subject":     "",
        "email_body":        "",
        "email_key_hook":    "",
        "eval_passed":       False,
        "eval_feedback":     "",
        "eval_quality_score": 0,
        "hallucinated_claims": [],
        "loop_count":        0,
        "max_loops":         3,
        "status":            "running",
        "warning_flag":      False,
        "human_action":      None,
        "human_edited_body": None,
        "resume_text":       resume_text,
        "candidate_name":    candidate_name,
        "candidate_email":   candidate_email,
    }


# ── Human-in-the-loop CLI ─────────────────────────────────────────────────────

def get_human_decision(interrupted_state: dict) -> str:
    """
    Renders the paused email to the terminal and collects human input.
    Returns a decision string: "send" | "edit:<body>" | "reject:<reason>"
    """
    vals = interrupted_state.get("values", interrupted_state)

    console.print("\n")
    console.print(Panel.fit(
        f"[bold]Company:[/bold]       {vals.get('company_name')}\n"
        f"[bold]Email to:[/bold]      {vals.get('contact_email')}\n"
        f"[bold]Match score:[/bold]   {vals.get('match_score')}/100\n"
        f"[bold]Quality score:[/bold] {vals.get('eval_quality_score')}/100\n"
        + (f"[bold red]⚠️  WARNING:[/bold red] Hit max retries. Last critique:\n{vals.get('eval_feedback', '')}\n"
           if vals.get("warning_flag") else "")
        + (f"[bold red]🔴 Hallucinations:[/bold red] {vals.get('hallucinated_claims')}\n"
           if vals.get("hallucinated_claims") else ""),
        title="[bold yellow]⏸  HUMAN REVIEW[/bold yellow]",
        border_style="yellow"
    ))

    console.print(Panel(
        f"[bold]Subject:[/bold] {vals.get('email_subject')}\n\n{vals.get('email_body')}",
        title="[cyan]Draft Email[/cyan]",
        border_style="cyan"
    ))

    console.print("[bold]Actions:[/bold]")
    console.print("  [green]send[/green]              → Approve and log this email")
    console.print("  [yellow]edit:<new body>[/yellow]   → Replace body and approve")
    console.print("  [red]reject:<reason>[/red]   → Discard this company\n")

    while True:
        decision = console.input("[bold]Your decision:[/bold] ").strip()
        if not decision:
            continue
        dl = decision.lower()
        if dl == "send" or dl.startswith("edit:") or dl.startswith("reject:"):
            return decision
        console.print("[red]Invalid input. Use: send | edit:<body> | reject:<reason>[/red]")


# ── Single company runner ─────────────────────────────────────────────────────

def run_company(
    graph,
    company_url: str,
    company_name: str,
    contact_email: str,
    resume_text: str,
    candidate_name: str,
    candidate_email: str,
) -> str:
    """
    Runs the full pipeline for one company.
    Handles the interrupt() pause for human review.
    Returns the final status string.
    """
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    initial_state = make_initial_state(
        company_url, company_name, contact_email,
        resume_text, candidate_name, candidate_email
    )

    console.rule(f"[bold blue]Processing: {company_name}[/bold blue]")

    # ── Phase 1: Run until interrupt (human review gate) ──────────────────────
    result = graph.invoke(initial_state, config=config)

    # Check if graph reached a natural end (dropped, error)
    current_state = graph.get_state(config)
    
    # If graph is done (no interrupts pending), return status
    if not current_state.next:
        final_vals = current_state.values
        status = final_vals.get("status", "unknown")
        if status == "dropped":
            console.print(f"[yellow]⤵  {company_name} dropped (score < 70)[/yellow]")
        return status

    # ── Phase 2: Human decision ───────────────────────────────────────────────
    decision = get_human_decision(current_state.values)

    # ── Phase 3: Resume graph with human decision ─────────────────────────────
    graph.invoke(Command(resume=decision), config=config)

    final_state = graph.get_state(config)
    status = final_state.values.get("status", "unknown")

    status_color = {
        "approved": "green",
        "rejected": "red",
        "dropped":  "yellow",
    }.get(status, "white")

    console.print(f"[{status_color}]✅ {company_name}: {status}[/{status_color}]\n")
    return status


# ── Batch runner ──────────────────────────────────────────────────────────────

def run_batch(csv_path: str, resume_text: str, candidate_name: str, candidate_email: str):
    """Process multiple companies from a CSV file."""
    if not os.path.exists(csv_path):
        console.print(f"[red]CSV not found: {csv_path}[/red]")
        sys.exit(1)

    with open(csv_path) as f:
        companies = list(csv.DictReader(f))

    console.print(f"\n[cyan]Loaded {len(companies)} companies from {csv_path}[/cyan]\n")

    graph = compile_graph()
    results = []

    for i, row in enumerate(companies):
        name  = row.get("company_name", "").strip()
        url   = row.get("website", "").strip()
        email = row.get("contact_email", "").strip()

        if not url:
            console.print(f"[yellow]Skipping {name}: no URL[/yellow]")
            continue

        status = run_company(
            graph, url, name, email,
            resume_text, candidate_name, candidate_email
        )
        results.append({"company": name, "status": status})

    # Summary table
    table = Table(title="Batch Summary", show_header=True)
    table.add_column("Company", style="cyan")
    table.add_column("Status",  style="bold")

    for r in results:
        color = {"approved": "green", "rejected": "red", "dropped": "yellow"}.get(r["status"], "white")
        table.add_row(r["company"], f"[{color}]{r['status']}[/{color}]")

    console.print(table)


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    console.print(BANNER)

    parser = argparse.ArgumentParser(description="AI Internship Outreach Agent")
    parser.add_argument("--url",       help="Single company URL")
    parser.add_argument("--name",      help="Company name", default="Unknown")
    parser.add_argument("--email",     help="Contact email", default="")
    parser.add_argument("--batch",     help="CSV file for batch processing")
    parser.add_argument("--resume",    help="Path to resume PDF", default="data/resume.pdf")
    parser.add_argument("--use-cache", action="store_true", help="Skip resume re-parse")
    args = parser.parse_args()

    # Load resume
    console.print(f"[dim]Loading resume from {args.resume}...[/dim]")
    resume_text, profile = load_resume(args.resume)
    candidate_name  = profile.get("name", "Candidate")
    candidate_email = profile.get("email", "")
    console.print(f"[green]Resume loaded:[/green] {candidate_name} ({candidate_email})\n")

    if args.batch:
        run_batch(args.batch, resume_text, candidate_name, candidate_email)

    elif args.url:
        graph = compile_graph()
        run_company(
            graph,
            company_url=args.url,
            company_name=args.name,
            contact_email=args.email,
            resume_text=resume_text,
            candidate_name=candidate_name,
            candidate_email=candidate_email,
        )

    else:
        parser.print_help()
        console.print("\n[yellow]Example:[/yellow]")
        console.print("  python main.py --url https://cohere.com --name Cohere --email careers@cohere.com")
        console.print("  python main.py --batch data/startups.csv\n")


if __name__ == "__main__":
    main()
