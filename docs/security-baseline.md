# Security baseline

Controls for this project's real threat model: a fooled or prompt-injected agent,
leaked keys, bad input, and a database that must not be damaged. Status is honest:
DONE means it exists in the repo today, NOT DONE means it is still to build.

| # | Control | Status |
|---|---------|--------|
| 1 | Settings and keys come only from environment variables. `.env` is git-ignored and agents cannot read it. | DONE |
| 2 | Two database accounts: an owner for setup and ingest, a read-only reader for the agent. | DONE |
| 3 | Database CHECK rules on slug, chunk_set, heading and content size. | DONE |
| 4 | Tests and ingest refuse to run against a non-local database (`scripts/check_env.py`). | DONE |
| 5 | Retrieval validates `chunk_set` and `top_k`, uses parameterised SQL, reader account only. | NOT DONE (Milestone 1) |
| 6 | Ingest is idempotent: one transaction per document, no duplicates on re-run. | NOT DONE (Milestone 1) |
| 7 | Keys and connection strings are never logged, printed or returned. | NOT DONE (checked per milestone) |
| 8 | Document text is wrapped and treated as data, never as instructions. | NOT DONE (Milestone 2) |
| 9 | Model tool arguments are validated and unknown tools are rejected. | NOT DONE (Milestone 2) |
| 10 | Question length and step limits cap cost and abuse. | NOT DONE (Milestone 2) |
