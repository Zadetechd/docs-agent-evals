"""Tests for the pure parts of ingestion. No database and no network needed."""

import re
import secrets
from pathlib import Path

import pytest
from pydantic import ValidationError

from app import db, ingest
from app.config import get_settings
from app.embeddings import EmbeddingError, HashEmbedder
from app.ingest import (
    IngestError,
    IngestRequest,
    content_hash,
    discover_files,
    extract_title,
    prepare_document,
    slug_for,
)
from app.retrieval import ChunkSetIncompleteError, read_section_chunks, search

APP_DIR = Path(ingest.__file__).parent


def _make_corpus(root: Path, files: dict[str, str]) -> None:
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def test_slug_is_lowercased_stem():
    assert slug_for(Path("Tutorial_CORS.md")) == "tutorial_cors"
    assert slug_for(Path("deployment_server-workers.md")) == "deployment_server-workers"


@pytest.mark.parametrize("name", ["bad name.md", "a.b.md", "café.md", ("x" * 121) + ".md"])
def test_bad_slug_is_a_clear_error(name):
    with pytest.raises(IngestError, match="Invalid document slug"):
        slug_for(Path(name))


def test_title_is_first_h1_of_cleaned_text():
    assert extract_title("intro\n\n# CORS\n\n## Sub\n# Later", "x") == "CORS"


def test_title_ignores_hash_comment_inside_code_block():
    text = "```python\n# not a title\n```\n\n# Real title\n"
    assert extract_title(text, "x") == "Real title"


def test_title_falls_back_to_slug():
    assert extract_title("no heading here\n## only h2", "my_slug") == "my_slug"
    assert extract_title("# " + "t" * 301, "my_slug") == "my_slug"


def test_content_hash_is_64_hex_and_depends_on_bytes():
    h = content_hash(b"hello")
    assert re.fullmatch(r"[0-9a-f]{64}", h)
    assert h != content_hash(b"hello!")


def test_discovery_skips_missing_injected_folder_and_sorts(tmp_path):
    _make_corpus(
        tmp_path,
        {
            "corpus/fastapi/b_page.md": "# B",
            "corpus/fastapi/A_page.md": "# A",
            "corpus/fastapi/notes.txt": "ignored",
        },
    )
    files = discover_files(tmp_path)
    assert [f.slug for f in files] == ["a_page", "b_page"]


def test_discovery_includes_injected_folder_when_present(tmp_path):
    _make_corpus(
        tmp_path,
        {"corpus/fastapi/a.md": "# A", "corpus/_injected/trap.md": "# Trap"},
    )
    assert [f.slug for f in discover_files(tmp_path)] == ["a", "trap"]


def test_slug_collision_fails_loudly(tmp_path):
    _make_corpus(
        tmp_path,
        {"corpus/fastapi/same.md": "# A", "corpus/_injected/Same.md": "# B"},
    )
    with pytest.raises(IngestError, match="share the slug"):
        discover_files(tmp_path)


def test_symlinks_are_skipped(tmp_path):
    _make_corpus(tmp_path, {"corpus/fastapi/real.md": "# Real", "outside.md": "# Out"})
    link = tmp_path / "corpus" / "fastapi" / "link.md"
    try:
        link.symlink_to(tmp_path / "outside.md")
    except (OSError, NotImplementedError):
        pytest.skip("symlinks not allowed on this machine")
    assert [f.slug for f in discover_files(tmp_path)] == ["real"]


@pytest.mark.parametrize(
    ("chunk_set", "size", "overlap"),
    [
        ("W600", 600, 60),
        ("w600; DROP TABLE chunks", 600, 60),
        ("", 600, 60),
        ("a" * 41, 600, 60),
        ("w600", 0, 0),
        ("w600", -5, 0),
        ("w600", 2001, 60),
        ("w600", 600, -1),
        ("w600", 600, 600),
        ("w600", 600, 700),
    ],
)
def test_invalid_request_rejected(chunk_set, size, overlap):
    with pytest.raises(ValidationError):
        IngestRequest(chunk_set=chunk_set, size=size, overlap=overlap)


def test_valid_request_and_extra_fields_forbidden():
    assert IngestRequest(chunk_set="w600", size=600, overlap=60).size == 600
    with pytest.raises(ValidationError):
        IngestRequest(chunk_set="w600", size=600, overlap=60, extra="x")


def test_ingest_corpus_validates_before_touching_database(monkeypatch):
    def no_connect(*args, **kwargs):
        raise AssertionError("database must not be opened")

    monkeypatch.setattr(ingest, "connect", no_connect)
    with pytest.raises(ValidationError):
        ingest.ingest_corpus("BAD SET", 600, 60, HashEmbedder(), "postgresql://x/y")


def test_embedding_text_has_title_and_heading_but_stored_content_does_not():
    raw = b"# Page Title\n\nIntro words.\n\n## Part One\n\nBody of part one.\n"
    doc = prepare_document("page", raw, "corpus/fastapi/page.md", 50, 5)

    assert doc.title == "Page Title"
    assert doc.source_path == "corpus/fastapi/page.md"
    assert len(doc.content_hash) == 64
    part = next(c for c in doc.chunks if c.heading == "Part One")
    assert "Page Title" in part.embedding_text
    assert "Part One" in part.embedding_text
    assert "Body of part one." in part.embedding_text
    # The stored content is only the original text.
    assert part.content == "Body of part one."
    assert "Page Title" not in part.content
    assert "Part One" not in part.content
    assert part.word_count == 4
    assert [c.chunk_index for c in doc.chunks] == list(range(len(doc.chunks)))


def test_prepare_document_cleans_markup_and_is_repeatable():
    raw = b"# Title { #anchor }\n\n{* ../x.py *}\n\n<b>bold</b> text\n"
    first = prepare_document("t", raw, "p.md", 50, 5)
    second = prepare_document("t", raw, "p.md", 50, 5)
    assert first == second
    assert first.title == "Title"
    assert all("{*" not in c.content and "<b>" not in c.content for c in first.chunks)


def test_real_corpus_discovery_finds_pages_with_valid_slugs():
    files = discover_files(ingest.REPO_ROOT)
    assert files
    assert all(re.fullmatch(r"[a-z0-9_-]{1,120}", f.slug) for f in files)


def test_ingest_rejects_overlong_embedder_id_before_touching_database(monkeypatch):
    def no_connect(*args, **kwargs):
        raise AssertionError("database must not be opened")

    class LongId(HashEmbedder):
        embedder_id = "x" * 101

    monkeypatch.setattr(ingest, "connect", no_connect)
    with pytest.raises(IngestError, match="Embedder id"):
        ingest.ingest_corpus("t", 600, 60, LongId(), "postgresql://x/y")


def test_ingest_never_uses_the_reader_connection():
    source = (APP_DIR / "ingest.py").read_text(encoding="utf-8").lower()
    assert "reader_database_url" not in source
    assert "reader" not in source.replace("read-only", "")


def test_search_and_retrieval_do_not_import_ingest():
    for name in ("retrieval.py", "search.py"):
        source = (APP_DIR / name).read_text(encoding="utf-8")
        assert not re.search(r"^\s*(from|import)\s+app\.ingest\b", source, re.M)
        assert not re.search(r"^\s*from\s+app\s+import\s+.*\bingest\b", source, re.M)


# ---- command line behaviour ----

VALID_URL = "postgresql://user:pw@localhost:5432/db"


def _valid_env(monkeypatch, tmp_path):
    """Valid settings from env only. chdir so no real .env file is read."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATABASE_URL", VALID_URL)
    monkeypatch.setenv("READER_DATABASE_URL", VALID_URL)
    get_settings.cache_clear()


def test_main_malformed_database_url_prints_no_url_and_exits_nonzero(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATABASE_URL", "not-a-url-SECRETPW")
    monkeypatch.setenv("READER_DATABASE_URL", VALID_URL)
    get_settings.cache_clear()
    try:
        code = ingest.main(["--chunk-set", "t"])
    finally:
        get_settings.cache_clear()
    out = capsys.readouterr()
    assert code == 2
    for text in (out.out, out.err):
        assert "SECRETPW" not in text
        assert "not-a-url" not in text
        assert "Traceback" not in text
    assert "DATABASE_URL" in out.err


def test_main_unexpected_exception_prints_class_only(monkeypatch, tmp_path, capsys):
    _valid_env(monkeypatch, tmp_path)

    def boom(*args, **kwargs):
        raise RuntimeError("secret-token-123")

    monkeypatch.setattr(ingest, "get_embedder", boom)
    try:
        code = ingest.main(["--chunk-set", "t"])
    finally:
        get_settings.cache_clear()
    out = capsys.readouterr()
    assert code == 1
    assert "RuntimeError" in out.err
    assert "secret-token-123" not in out.err + out.out
    assert "Traceback" not in out.err + out.out


def test_main_bad_arguments_still_return_2(monkeypatch, tmp_path, capsys):
    _valid_env(monkeypatch, tmp_path)
    try:
        code = ingest.main(["--chunk-set", "BAD NAME"])
    finally:
        get_settings.cache_clear()
    err = capsys.readouterr().err
    assert code == 2
    assert "invalid arguments" in err
    assert "invalid configuration" not in err


# ---- database test (skipped when Postgres is not reachable) ----


class _FailOnSecondDocEmbedder:
    """Works for the first document, raises for the second."""

    name = "fail-on-second"
    model = "fail-on-second"
    embedder_id = "fail-on-second-768"

    def __init__(self):
        self._inner = HashEmbedder()
        self._calls = 0

    def embed_documents(self, texts):
        self._calls += 1
        if self._calls >= 2:
            raise RuntimeError("embedding service down")
        return self._inner.embed_documents(texts)

    def embed_query(self, text):
        return self._inner.embed_query(text)


@pytest.mark.db
def test_failure_on_second_document_keeps_first_document(tmp_path):
    try:
        settings = get_settings()
    except ValidationError:
        pytest.skip("No valid .env settings for the database.")
    owner_url = str(settings.database_url)
    if not db.ping(owner_url):
        pytest.skip("Database not reachable. Start it with: docker compose up -d")
    db.init_db()

    tag = secrets.token_hex(4)
    chunk_set = f"test_{tag}"
    slug_one = f"zz-test-{tag}-a"
    slug_two = f"zz-test-{tag}-b"
    _make_corpus(
        tmp_path,
        {
            f"corpus/fastapi/{slug_one}.md": "# One\n\nFirst page has a few words.\n",
            f"corpus/fastapi/{slug_two}.md": "# Two\n\nSecond page has a few words.\n",
        },
    )
    try:
        with pytest.raises(RuntimeError):
            ingest.ingest_corpus(
                chunk_set, 600, 60, _FailOnSecondDocEmbedder(), owner_url, corpus_root=tmp_path
            )
        with db.connect(owner_url) as conn:
            counts = dict(
                conn.execute(
                    "SELECT d.slug, count(c.id) FROM documents d "
                    "LEFT JOIN chunks c ON c.document_id = d.id AND c.chunk_set = %s "
                    "WHERE d.slug = ANY(%s) GROUP BY d.slug",
                    (chunk_set, [slug_one, slug_two]),
                ).fetchall()
            )
        assert counts.get(slug_one, 0) >= 1
        assert counts.get(slug_two, 0) == 0
        # Every stored chunk records which embedder made its vector.
        with db.connect(owner_url) as conn:
            ids = conn.execute(
                "SELECT DISTINCT embedder FROM chunks WHERE chunk_set = %s", (chunk_set,)
            ).fetchall()
        assert ids == [("fail-on-second-768",)]
        # The failed run must not look finished.
        assert _completed_at(owner_url, chunk_set) is None
    finally:
        with db.connect(owner_url) as conn:
            conn.execute("DELETE FROM chunks WHERE chunk_set = %s", (chunk_set,))
            conn.execute("DELETE FROM chunk_sets WHERE name = %s", (chunk_set,))
            conn.execute("DELETE FROM documents WHERE slug = ANY(%s)", ([slug_one, slug_two],))
            conn.commit()


def test_main_embedding_error_prints_full_message(monkeypatch, tmp_path, capsys):
    _valid_env(monkeypatch, tmp_path)
    message = (
        "Gemini rate limit (HTTP 429): gave up after 3 retries. "
        "Try again later or lower EMBED_BATCH_SIZE."
    )

    def boom(*args, **kwargs):
        raise EmbeddingError(message)

    monkeypatch.setattr(ingest, "get_embedder", boom)
    try:
        code = ingest.main(["--chunk-set", "t"])
    finally:
        get_settings.cache_clear()
    out = capsys.readouterr()
    assert code == 1
    assert out.err == f"Error: {message}\n"
    assert "Traceback" not in out.err + out.out


def _completed_at(owner_url, chunk_set):
    """completed_at of the chunk_sets row. Fails the test if there is no row at all."""
    with db.connect(owner_url) as conn:
        row = conn.execute(
            "SELECT completed_at FROM chunk_sets WHERE name = %s", (chunk_set,)
        ).fetchone()
    assert row is not None, "ingest should have created a chunk_sets row"
    return row[0]


class _FailOnDocumentEmbedder(HashEmbedder):
    """Hash vectors, but the Nth call (one call per document) raises an EmbeddingError."""

    def __init__(self, fail_on_call):
        super().__init__()
        self._fail_on_call = fail_on_call
        self._calls = 0

    def embed_documents(self, texts):
        self._calls += 1
        if self._calls == self._fail_on_call:
            raise EmbeddingError("test: embedding service down")
        return super().embed_documents(texts)


@pytest.mark.db
def test_interrupted_ingest_is_incomplete_and_a_full_rerun_makes_it_searchable(tmp_path, owner_url):
    tag = secrets.token_hex(4)
    chunk_set = f"test_{tag}"
    slugs = [f"zz-test-{tag}-{letter}" for letter in "abcd"]
    _make_corpus(
        tmp_path,
        {
            f"corpus/fastapi/{slug}.md": f"# Page {slug}\n\n## Part\n\nzebra{i} words here.\n"
            for i, slug in enumerate(slugs)
        },
    )
    corpus = {"corpus_root": tmp_path}
    try:
        # The embedder fails on document 3, after documents 1 and 2 were saved.
        with pytest.raises(EmbeddingError):
            ingest.ingest_corpus(
                chunk_set, 600, 60, _FailOnDocumentEmbedder(3), owner_url, **corpus
            )
        assert _completed_at(owner_url, chunk_set) is None
        with db.connect(owner_url) as conn:
            saved = conn.execute(
                "SELECT count(*) FROM chunks WHERE chunk_set = %s", (chunk_set,)
            ).fetchone()[0]
        assert saved >= 2  # the half-built data is there, but search must not use it
        with pytest.raises(ChunkSetIncompleteError) as info:
            search("zebra0 words", chunk_set, 3, HashEmbedder())
        assert str(info.value) == (
            f"Chunk set {chunk_set} is incomplete (last ingest did not finish). Re-run ingest."
        )
        with pytest.raises(ChunkSetIncompleteError):
            read_section_chunks(slugs[0], chunk_set, "Part")

        # A full re-run finishes the set and makes it searchable.
        stats = ingest.ingest_corpus(chunk_set, 600, 60, HashEmbedder(), owner_url, **corpus)
        assert _completed_at(owner_url, chunk_set) is not None
        with db.connect(owner_url) as conn:
            counts = conn.execute(
                "SELECT doc_count, chunk_count FROM chunk_sets WHERE name = %s", (chunk_set,)
            ).fetchone()
        assert counts == (4, stats.chunks)
        assert search("zebra0 words", chunk_set, 3, HashEmbedder())
        assert read_section_chunks(slugs[0], chunk_set, "Part")

        # Starting a new run clears "finished" again, so a failing re-run is refused again.
        with pytest.raises(EmbeddingError):
            ingest.ingest_corpus(
                chunk_set, 600, 60, _FailOnDocumentEmbedder(2), owner_url, **corpus
            )
        assert _completed_at(owner_url, chunk_set) is None
        with pytest.raises(ChunkSetIncompleteError):
            search("zebra0 words", chunk_set, 3, HashEmbedder())

        ingest.ingest_corpus(chunk_set, 600, 60, HashEmbedder(), owner_url, **corpus)
        assert search("zebra0 words", chunk_set, 3, HashEmbedder())
    finally:
        with db.connect(owner_url) as conn:
            conn.execute("DELETE FROM chunks WHERE chunk_set = %s", (chunk_set,))
            conn.execute("DELETE FROM chunk_sets WHERE name = %s", (chunk_set,))
            conn.execute("DELETE FROM documents WHERE slug = ANY(%s)", (slugs,))
            conn.commit()
