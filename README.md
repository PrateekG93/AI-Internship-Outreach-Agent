# 🤖 AI Internship Outreach Agent

A fully autonomous cold email agent built with **LangGraph**, **Groq (Llama 3.3 70B)**, and **Python**. It scrapes company websites, scores candidate fit, generates targeted outreach emails, self-evaluates them, and asks for human approval — all from a single CLI command.

---

## ✨ What It Does

```
Company URL → Scrape → Match → Generate Email → Evaluate → Human Review → Log to DB
```

| Step | Node | What happens |
|------|------|-------------|
| 1 | **Scraper** | Fetches and cleans company website text |
| 2 | **Matcher** | Scores candidate fit (0–100) against the company using LLM |
| 3 | **Router** | Drops companies scoring below 70 automatically |
| 4 | **Generator** | Writes a specific, non-generic cold email (3 paragraphs, 100–150 words) |
| 5 | **Evaluator** | Checks for hallucinations, generic phrases, weak endings, quality ≥ 75 |
| 6 | **Human Loop** | Shows you the draft — you `send`, `edit:`, or `reject:` |
| 7 | **Persist** | Saves everything to SQLite (`output/outreach_log.db`) |

---

## 🚀 Quick Start

### 1. Clone & Setup

```bash
git clone https://github.com/PrateekG93/ai-outreach-agent.git
cd ai-outreach-agent
bash setup.sh
```

### 2. Add your Groq API key

Get a free key at [console.groq.com](https://console.groq.com) → create an API key.

```bash
cp .env.example .env
# Edit .env and paste your key:
# GROQ_API_KEY=gsk_...
```

### 3. Add your resume

```bash
cp ~/Downloads/YourResume.pdf data/resume.pdf
```

### 4. Run

```bash
source venv/bin/activate

# Single company
python main.py --url https://cohere.com --name "Cohere" --email careers@cohere.com

# Batch from CSV
python main.py --batch data/startups.csv
```

---

## 📋 Human Review Interface

When the agent finishes generating and evaluating an email, it pauses and shows you a preview:

```
╭───────── ⏸  HUMAN REVIEW ──────────╮
│ Company:       Cohere              │
│ Match score:   90/100              │
│ Quality score: 92/100              │
╰────────────────────────────────────╯

  Subject: NLP Expertise for Command A+

  [email body...]

Actions:
  send              → Approve and log
  edit:<new body>   → Replace body and approve
  reject:<reason>   → Discard this company
```

---

## 📁 Project Structure

```
outreach_v2/
├── main.py                  # CLI entry point
├── agents/
│   ├── nodes.py             # All LangGraph node functions (scrape, match, generate, evaluate, persist)
│   ├── pipeline.py          # LangGraph graph definition & routing logic
│   ├── resume_loader.py     # PDF text extraction + candidate profile parsing
│   └── state.py             # Pydantic state schema (AgentState, MatchResult, EmailDraft, EvalResult)
├── data/
│   └── resume.pdf           # ← Put your resume here (gitignored)
├── output/
│   └── outreach_log.db      # SQLite log of all runs (gitignored)
├── config/
│   └── settings.json        # Optional: Google Sheets sync config
├── requirements.txt
├── setup.sh
└── .env.example
```

---

## ⚙️ Configuration

### Batch CSV format

Create `data/startups.csv`:

```csv
company_name,website,contact_email
Cohere,https://cohere.com,careers@cohere.com
Mistral AI,https://mistral.ai,jobs@mistral.ai
```

### Optional: Google Sheets Sync

If you want results auto-synced to a Google Sheet, create `config/settings.json`:

```json
{
  "google_sheet_id": "YOUR_SHEET_ID",
  "credentials_path": "config/credentials.json"
}
```

Leave this unconfigured and the agent silently skips it — SQLite always works regardless.

---

## 🛡️ Email Quality Controls

The evaluator enforces strict rules before anything reaches you:

- ❌ **Hallucination check** — flags any claim not found in the scraped website text
- ❌ **Generic phrase block** — rejects emails containing: *"passionate about"*, *"great fit"*, *"excited to"*, *"I would love to"*, etc.
- ❌ **Weak ending block** — rejects: *"I would like to discuss"*, *"please consider"*, etc.
- ❌ **Quality threshold** — must score ≥ 75/100 to pass
- 🔁 **Auto-retry** — fails → regenerates with critique feedback (up to 3 attempts)
- ⚠️ **Warning flag** — if all 3 attempts fail, you're shown the best attempt with a warning

---

## 🧱 Tech Stack

| Library | Role |
|---------|------|
| [LangGraph](https://github.com/langchain-ai/langgraph) | Agent orchestration & stateful graph |
| [langchain-groq](https://python.langchain.com/docs/integrations/chat/groq/) | Groq LLM client (Llama 3.3 70B) |
| [pdfplumber](https://github.com/jsvine/pdfplumber) | Resume PDF text extraction |
| [BeautifulSoup4](https://www.crummy.com/software/BeautifulSoup/) | Website scraping |
| [Pydantic v2](https://docs.pydantic.dev/) | Structured output validation |
| [Rich](https://github.com/Textualize/rich) | Terminal UI |
| SQLite | Outreach log persistence |

---

## 🔒 Security Notes

- `.env` is gitignored — your API key **never** touches GitHub
- `data/resume.pdf` and `output/` are gitignored — your personal data stays local
- `config/credentials.json` (Google Sheets creds) is gitignored

---

## 📄 License

MIT
