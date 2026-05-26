# 🤖 AI Internship Outreach Agent

[![LangGraph](https://img.shields.io/badge/LangGraph-Agent_Orchestration-blue.svg)](https://github.com/langchain-ai/langgraph)
[![Groq](https://img.shields.io/badge/Groq-Llama_3.3_70B-orange.svg)](https://groq.com)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.109.2-009688.svg?logo=fastapi)](https://fastapi.tiangolo.com)
[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg?logo=python)](https://python.org)

A fully autonomous, self-learning cold email agent built with **LangGraph**, **Groq (Llama 3.3 70B)**, and **FastAPI**. 

It scrapes company websites, scores candidate fit against an uploaded resume, generates targeted outreach emails, self-evaluates them for hallucinations and quality, and learns from human edits via **RAG Style Memory**.

This project is built to demonstrate **AI agent orchestration**, **evaluation pipelines**, and **human-in-the-loop workflows**.

---

## ✨ System Architecture

The system is designed as a multi-node agent running on a FastAPI backend, interacting via Server-Sent Events (SSE) with a responsive web interface. 

It explicitly avoids complex multi-tenant SaaS architecture (like authentication or heavy database schemas) in favor of focusing on **AI Engineering Depth**.

### The LangGraph Flow
```mermaid
graph TD
    A[User Uploads Resume & Company URL] --> B[Node 1: Scraper]
    B --> C[Node 2: Matcher]
    C -->|Score < 70| D[Drop Company]
    C -->|Score >= 70| E[Node 3: Style Memory RAG]
    E --> F[Node 4: Generator]
    F --> G[Node 5: Evaluator]
    G -->|Failed| F
    G -->|Passed or Max Retries| H[Node 6: Human Review UI]
    H --> I[Node 7: Persist & Learn]
```

---

## 🧠 Core AI Features

### 1. Hallucination Detection & Evaluation
The Evaluator node enforces strict rules before an email is presented for review:
- ❌ **Hallucination check** — Flags any technical claim, product, or project not found in the scraped website text.
- ❌ **Generic phrase block** — Rejects low-effort AI phrases (*"passionate about"*, *"great fit"*).
- ❌ **Weak ending block** — Forces a confident, direct call to action.
- 🔁 **Auto-retry Loop** — If an email fails, the Generator gets explicit critique feedback and regenerates (up to 3 times).

### 2. Style Memory (RAG)
The agent learns your writing style over time. 
- When a human edits an email in the review UI, it is saved to SQLite.
- On subsequent runs, the Generator queries the database for the 3 most recent human edits.
- It injects these into the system prompt as Few-Shot examples, adapting the LLM's tone to match your actual writing style.

> **Note on Style Memory Limitation**: Because this is a public demo without user authentication, the Style Memory is currently **global**. Edits made by any visitor will influence the generation style for subsequent visitors. In a production environment, this would be isolated using session IDs or user accounts.

### 3. Human-in-the-Loop Review
The graph explicitly pauses execution (`interrupt`) at the Review node. The human operator can:
- **Send**: Approves the email as-is.
- **Edit**: Modifies the email (which reinforces the Style Memory).
- **Reject**: Drops the company.
All decisions are logged.

---

## 🚀 Local Development

### 1. Clone & Setup
```bash
git clone https://github.com/PrateekG93/ai-outreach-agent.git
cd ai-outreach-agent
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Add your Groq API key
Get a free key at [console.groq.com](https://console.groq.com).
```bash
cp .env.example .env
# Edit .env and paste your key: GROQ_API_KEY=gsk_...
```

### 3. Run the Web App
```bash
uvicorn web.app:app --host 0.0.0.0 --port 8000 --reload
```
Open `http://localhost:8000` in your browser.

---

## 🗄️ Persistence & Integrations

- **SQLite:** All runs, emails, and human edits are logged locally to `output/outreach_log.db`.
- **Google Sheets (Optional):** If `config/settings.json` and a GCP `credentials.json` are present, the agent will automatically append approved/rejected rows to a live Google Sheet.

---

## 🔮 Future Improvements

While this project achieves its primary goal of demonstrating advanced agent workflows, future enhancements could include:
1. **User Authentication & Session Isolation:** Tying the Style Memory to specific user accounts instead of a global pool.
2. **Automated Sending:** Connecting to the Gmail API or SendGrid to physically dispatch approved emails.
3. **Batch Processing UI:** Allowing users to upload a CSV of 50 companies and bypassing the Human Review node to generate bulk spreadsheets asynchronously.

---
*Built for tech internship outreach.*
