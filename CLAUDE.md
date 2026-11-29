# CLAUDE.md

All project rules live in AGENTS.md and apply in full — including the strict Git policy.

@AGENTS.md

## Claude-specific notes

- Shell is Windows (PowerShell / Git Bash). Use forward-slash paths in Bash.
- Python packages are installed in the user's global Python 3.11 site-packages; no venv is in use.
- The embedding model `sentence-transformers/all-MiniLM-L6-v2` is already in the local HuggingFace cache.
- Work one phase at a time and wait for the user's approval before starting the next phase.
- The user is preparing to explain this project in a technical interview: for each major component,
  explain what problem it solves, why this technology, how it works internally, the key math,
  alternatives, and likely interviewer questions.
