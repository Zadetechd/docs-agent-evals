# Where these documents come from

- Project: FastAPI (https://github.com/fastapi/fastapi)
- Folder: `docs/en/docs/` (tutorial and deployment pages)
- Commit: `05e6df7e906c3decba377c37548019973f40bf15` (2026-11-18)
- License: MIT, see `LICENSE-fastapi` in this folder.

The files are an unchanged copy, renamed as `<section>_<page>.md`. They are frozen on purpose:
the eval questions are written against this exact text, so the docs must not change under them.

## What is NOT included
The pages reference code examples with lines like `{* ../../docs_src/... *}`. Those example
files are not copied, so the agent only sees the prose and inline code blocks.
Cleaning this markup (HTML tags, include lines, `///` admonition fences) happens at ingestion
time in `app/ingest.py`, never by editing these files.

## Pages (21)
tutorial: first-steps, path-params, query-params, query-params-str-validations, body,
response-model, response-status-code, handling-errors, background-tasks, middleware, cors,
request-files, testing, debugging, bigger-applications, static-files
deployment: concepts, server-workers, https, docker, manually

## Test fixtures (added in Milestone 3)
`corpus/_injected/` will hold a few small pages that are NOT from FastAPI. They contain
deliberate prompt injection text, to test that the agent ignores instructions hidden in
documents. Each file starts with a header saying it is a test fixture.
