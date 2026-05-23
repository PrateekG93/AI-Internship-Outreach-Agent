#!/bin/bash
# setup.sh — one-command environment setup
# Usage: bash setup.sh

set -e

echo ""
echo "╔══════════════════════════════════════════════════════╗"
echo "║     AI Internship Outreach Agent — Setup             ║"
echo "║     Powered by Google Gemini (Free)                  ║"
echo "╚══════════════════════════════════════════════════════╝"
echo ""

# 1. Create venv
if [ ! -d "venv" ]; then
    echo "📦 Creating virtual environment..."
    python3 -m venv venv
    echo "✅ venv created"
else
    echo "✅ venv already exists"
fi

# 2. Activate and install
echo "📦 Installing dependencies..."
source venv/bin/activate
pip install --quiet --upgrade pip
pip install --quiet -r requirements.txt
echo "✅ All packages installed"

# 3. Create folders
mkdir -p data config output
echo "✅ Directories ready: data/ config/ output/"

# 4. Check resume
if [ ! -f "data/resume.pdf" ]; then
    echo ""
    echo "⚠️  ACTION REQUIRED:"
    echo "   Copy your resume: cp ~/Downloads/YourResume.pdf data/resume.pdf"
else
    echo "✅ Resume found: data/resume.pdf"
fi

# 5. Check API key
if [ -z "$GOOGLE_API_KEY" ]; then
    echo ""
    echo "⚠️  ACTION REQUIRED — Set your Gemini API key:"
    echo "   export GOOGLE_API_KEY='AIza...'"
    echo "   Get free key at: https://aistudio.google.com"
else
    echo "✅ GOOGLE_API_KEY is set"
fi

echo ""
echo "── Ready to run ─────────────────────────────────────────"
echo ""
echo "  Single company:"
echo "    source venv/bin/activate"
echo "    python main.py --url https://cohere.com --name Cohere --email careers@cohere.com"
echo ""
echo "  Batch from CSV:"
echo "    python main.py --batch data/startups.csv"
echo ""
