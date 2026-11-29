# AGENTS.md — Instructions for AI coding agents

Applies to every AI coding agent working in this repository (Claude Code, Antigravity, others).

## Project

**CNDE NDT Document Intelligence Assistant** — a RAG question-answering system over Non-Destructive
Testing (NDT) PDFs, built for Problem Statement 01 of the CNDE IIT Madras AI/ML Hackathon.
It answers only from retrieved passages, cites document name + page, says
"Not found in the documents" when the corpus does not cover a question, and labels every answer
**Supported** or **Not fully supported** via an independent verification step.

Read [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) before changing code.

## Stack

| Layer | Choice |
|---|---|
| Frontend | React + Vite (`frontend/`) |
| Backend | Python 3.11 + FastAPI (`backend/app/`) |
| PDF extraction | PyMuPDF |
| Embeddings | sentence-transformers (`all-MiniLM-L6-v2`) |
| Vector store | ChromaDB (persistent, cosine space) |
| LLM | Google Gemini via the official `google-genai` SDK |
| Tests | pytest |

## Commands

```bash
# Backend (run from backend/)
python -m uvicorn app.main:app --reload --port 8000
python -m pytest -q

# Frontend (run from frontend/)
npm install
npm run dev
```

## Code layout rules

- `api/routes/` — HTTP only: parse request, call a service, return a schema. No business logic.
- `services/` — one responsibility per module (pdf, chunking, embedding, vector store, retrieval, llm, verification).
- `prompts/` — prompt templates live here, never inline in services.
- `schemas/` — Pydantic request/response models. These are the API contract.
- `core/config.py` — every tunable (chunk size, overlap, top-k, model names, thresholds) comes from settings, never hardcoded.
- Document ID, file name and page number must be preserved on every chunk from extraction through to the API response.

## Engineering rules

1. Inspect the existing code before modifying it; follow the folder structure.
2. Keep modules small, testable and free of unnecessary abstraction.
3. Secrets come from environment variables (`backend/.env`). Never hardcode or commit keys.
4. Do not add dependencies without a clear reason; pin them in `backend/requirements.txt`.
5. Do not silently change API contracts (`schemas/`); update the frontend and docs together with them.
6. Add tests for important functionality. Unit tests must not require network or a real API key — mock the LLM.
7. Never fabricate evaluation results. Metrics in `docs/EVALUATION.md` must come from actually running `evaluation/` scripts.
8. Similarity scores are not proof of correctness. They may be used to *decline*, never to *approve* an answer.
9. Update documentation when architecture changes, and explain non-obvious technical decisions.
10. Do not claim a feature works until it has been run or tested.

## Git policy (strict)

The user is the sole operator of Git. Agents must **never** run state-changing Git commands:
`add`, `commit`, `push`, `pull`, `merge`, `rebase`, `reset`, `checkout`, `switch`, `cherry-pick`,
`stash`, `tag`, branch creation, or remote changes. Read-only commands (`status`, `log`, `diff`) are allowed.

After each phase, report: summary, files changed, tests run with real results, known issues,
and suggested Conventional Commits with copy-paste-ready `git add` / `git commit` / `git push`
commands for the user to run manually. Only suggest as many commits as there are genuinely
independent changes.
