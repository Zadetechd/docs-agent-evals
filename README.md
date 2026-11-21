# Docs Agent with Evals

A small AI agent that answers questions about a frozen copy of the public FastAPI docs,
and an eval harness that measures how well it does, including where and why it fails.

**Status:** in progress. See [docs/ROADMAP.md](docs/ROADMAP.md).

## What it is
- **The agent:** Python 3.11 and FastAPI. Retrieves from Postgres with pgvector, uses up to
  3 tools with a step limit, returns a validated answer with sources.
- **The evals:** 28 hand-written questions (lookup, multi-step, unanswerable, prompt
  injection traps), scored with fixed rules, with a report and a failure note per run.

How it fits together: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)

## How to run

You need Python 3.11+ and Docker.

```bash
# 1. Settings
cp .env.example .env          # then edit the passwords (and your Gemini key later)

# 2. Database
docker compose up -d

# 3. Python environment
python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -e ".[dev]"

# 4. Create tables and the read-only account
python -m app.db init

# 5. Tests (no API key needed)
python -m pytest -q

# 6. API
uvicorn app.main:app --reload
# open http://127.0.0.1:8000/health
```

## Eval method
To be written in Milestone 4.

## Results
No results yet. Every number here will come from a real run saved in `reports/`.

## What failed and why
No results yet.

## What I would improve next
To be written after the real runs.

## Data
The corpus is a copy of FastAPI's docs (MIT license). See [corpus/SOURCE.md](corpus/SOURCE.md).