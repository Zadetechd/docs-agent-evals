-- Database tables for the docs agent.
-- Safe to run more than once: every statement checks if the thing already exists.

CREATE EXTENSION IF NOT EXISTS vector;

-- One row per source document (one markdown page).
CREATE TABLE IF NOT EXISTS documents (
    id           SERIAL PRIMARY KEY,
    slug         TEXT NOT NULL UNIQUE CHECK (slug ~ '^[a-z0-9_-]{1,120}$'),
    title        TEXT NOT NULL CHECK (length(title) BETWEEN 1 AND 300),
    source_path  TEXT NOT NULL CHECK (length(source_path) BETWEEN 1 AND 500),
    -- A fingerprint of the file content, so we can tell if a page changed.
    content_hash CHAR(64) NOT NULL,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- One row per chunk (a small piece of a document) with its embedding.
-- chunk_set lets us store different chunkings side by side, for example
-- "w600" (600 word chunks) and "w200" (200 word chunks), so eval runs can compare them.
CREATE TABLE IF NOT EXISTS chunks (
    id          BIGSERIAL PRIMARY KEY,
    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_set   TEXT NOT NULL CHECK (chunk_set ~ '^[a-z0-9_-]{1,40}$'),
    chunk_index INTEGER NOT NULL CHECK (chunk_index >= 0),
    heading     TEXT CHECK (heading IS NULL OR length(heading) <= 300),
    content     TEXT NOT NULL CHECK (length(content) BETWEEN 1 AND 20000),
    word_count  INTEGER NOT NULL CHECK (word_count > 0),
    embedding   vector(768) NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    -- The same chunk can never be stored twice for the same set.
    UNIQUE (document_id, chunk_set, chunk_index)
);

-- Which embedder made the vector (for example "gemini-embedding-001-768"). Vectors from
-- different embedders cannot be compared, so search refuses to mix them.
-- Added with ALTER so it also works on a database that already has rows: old rows get
-- 'unknown', which search treats as a mismatch, so they must be re-ingested.
-- If the column already exists, the whole statement (including the CHECK) is skipped.
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS embedder TEXT NOT NULL DEFAULT 'unknown'
    CHECK (char_length(embedder) BETWEEN 1 AND 100);

-- Fast "find the most similar chunks" index (cosine distance).
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS chunks_chunk_set_idx ON chunks (chunk_set);

-- One row per chunk set, saying if its last ingest finished. Ingest clears completed_at when
-- it starts and fills it (with the counts) only after EVERY document was saved. Search
-- refuses a set whose completed_at is empty, so a half-built set is never searched.
CREATE TABLE IF NOT EXISTS chunk_sets (
    name         TEXT PRIMARY KEY CHECK (name ~ '^[a-z0-9_-]{1,40}$'),
    embedder     TEXT NOT NULL CHECK (char_length(embedder) BETWEEN 1 AND 100),
    doc_count    INTEGER NOT NULL DEFAULT 0 CHECK (doc_count >= 0),
    chunk_count  INTEGER NOT NULL DEFAULT 0 CHECK (chunk_count >= 0),
    started_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    completed_at TIMESTAMPTZ
);
