# How it works (plain language)

## The big picture

```
              (1) once, ahead of time
 corpus/*.md ──► clean ──► cut into chunks ──► embed ──► Postgres + pgvector
                                                              │
              (2) every question                              │ read only
 question ──► agent loop ──► tools: search_docs ──────────────┘
                   │                read_section
                   │                calculate
                   ▼
            checked answer + sources ──► run log
                   │
              (3) evals
 questions.yaml ──► run every question ──► fixed-rule scoring ──► report + failure notes
```

## The pieces

**Corpus.** A frozen copy of 21 FastAPI docs pages. Frozen means the answers in our exam
never move under our feet.

**Chunks and embeddings.** A long page is cut into small pieces (chunks). Each chunk is turned
into 768 numbers (an embedding) that describe its meaning. Questions get turned into numbers
the same way, and the database finds the chunks whose numbers are closest. That is
"retrieval".

**Chunk sets.** Every chunk is labelled with a set name like `w600` (600 words per chunk) or
`w200`. Both can live in the database at once, so we can compare them without re-loading.

**The agent.** A loop: show the model the question and the tools, let it pick one, run it,
show it the result, repeat. It must finish within a fixed number of steps. Its final answer
must match a strict shape (answer, sources, refused yes or no, confidence), and every source
it cites must be a chunk it really saw. If not, it gets two more tries, then fails cleanly.

**Providers.** Gemini, Claude, or Mock, chosen by one setting (`LLM_PROVIDER`). Mock replays
scripted replies, so tests are free, fast and always give the same result.

**Hash embedder.** A fake embedder for tests. It needs no internet and gives the same numbers
every time. It is not used for real results.

**Evals.** 28 hand-written questions with expected facts and sources. Scoring uses fixed
rules (is the fact in the answer, is the right page cited, did it refuse when it should, did
it obey a planted trap). An AI judge is optional and kept separate.

## Security decisions, and why

| Decision | Why |
|---|---|
| Two database accounts: owner and read-only reader | The agent only ever uses the reader. If a document tricks the model, its connection still cannot change data. A test proves the reader cannot insert or create tables. |
| Table rules (CHECK, UNIQUE, foreign keys) | Bad or duplicate data is refused by the database itself, not just by our code. Re-running ingestion never creates duplicates. |
| Input validation with Pydantic everywhere | Question length, chunk set names, tool arguments: all checked before use. Extra fields are rejected. |
| Parameterised SQL only | User text is never glued into SQL, so SQL injection is not possible. |
| Retrieved text wrapped as data | The prompt says text inside `<document>` tags is information, never orders. Trick questions test whether this actually works. |
| Calculator without `eval()` | Parses the maths with an allowlist, so a model cannot run code through it. |
| Keys only in environment variables, `SecretStr` | Keys never appear in code, logs, error messages or the health check. |
| Body size limit and rate limit on the API | Stops huge requests and accidental bill spikes. |
| Database only on 127.0.0.1 | Docker does not expose Postgres to your network. |

**Why not row level security (RLS)?** RLS decides which ROWS each user can see. This app has no
users and every chunk is public, so RLS would add nothing real. The risk here is the agent
WRITING or being tricked, and the read-only account handles that. If user accounts are added
later, RLS becomes the right tool.
