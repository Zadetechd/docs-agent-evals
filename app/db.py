"""Database helpers.

Two accounts are used on purpose:
- the OWNER account sets up tables and loads documents (it can write)
- the READER account is what the agent uses when answering (it can only read)

If a document ever tricks the model into trying something harmful, the agent's
database connection still cannot insert, update or delete anything.

Run setup with:  python -m app.db init
"""

import re
import sys
from pathlib import Path

import psycopg
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict

from app.config import get_settings

SCHEMA_FILE = Path(__file__).with_name("schema.sql")
SAFE_NAME = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")
READ_ONLY_TABLES = ("documents", "chunks", "chunk_sets")


def connect(url: str) -> psycopg.Connection:
    """Open a connection with a short timeout so a dead database fails fast."""
    return psycopg.connect(url, connect_timeout=5)


def ping(url: str) -> bool:
    """Return True if the database answers a trivial query."""
    try:
        with connect(url) as conn:
            conn.execute("SELECT 1")
        return True
    except psycopg.Error:
        return False


def init_db() -> None:
    """Create tables and the read-only account. Safe to run more than once."""
    settings = get_settings()
    owner_url = str(settings.database_url)
    reader = conninfo_to_dict(str(settings.reader_database_url))

    reader_user = reader.get("user") or ""
    reader_password = reader.get("password") or ""
    db_name = conninfo_to_dict(owner_url).get("dbname") or ""

    # Names go into SQL as identifiers, so only allow plain lowercase names.
    for label, value in (("reader user", reader_user), ("database name", db_name)):
        if not SAFE_NAME.match(value):
            raise ValueError(f"Invalid {label} {value!r}: use lowercase letters, digits, _")
    if len(reader_password) < 12:
        raise ValueError("Reader password must be at least 12 characters.")

    with connect(owner_url) as conn:
        conn.execute(SCHEMA_FILE.read_text(encoding="utf-8"))

        role = sql.Identifier(reader_user)
        exists = conn.execute(
            "SELECT 1 FROM pg_roles WHERE rolname = %s", (reader_user,)
        ).fetchone()
        verb = sql.SQL("ALTER") if exists else sql.SQL("CREATE")
        # Passwords cannot be sent as query parameters here, so psycopg quotes it safely.
        conn.execute(
            sql.SQL("{} ROLE {} LOGIN PASSWORD {}").format(verb, role, sql.Literal(reader_password))
        )

        # Nobody but the owner may create tables in the public schema.
        conn.execute("REVOKE CREATE ON SCHEMA public FROM PUBLIC")
        conn.execute(
            sql.SQL("GRANT CONNECT ON DATABASE {} TO {}").format(sql.Identifier(db_name), role)
        )
        conn.execute(sql.SQL("GRANT USAGE ON SCHEMA public TO {}").format(role))
        for table in READ_ONLY_TABLES:
            conn.execute(
                sql.SQL("REVOKE ALL ON TABLE {} FROM {}").format(sql.Identifier(table), role)
            )
            conn.execute(
                sql.SQL("GRANT SELECT ON TABLE {} TO {}").format(sql.Identifier(table), role)
            )


def main(argv: list[str]) -> int:
    if argv[1:] == ["init"]:
        init_db()
        print("Database ready: tables created and read-only account set up.")
        return 0
    if argv[1:] == ["ping"]:
        settings = get_settings()
        ok = ping(str(settings.reader_database_url))
        print("Database reachable." if ok else "Database NOT reachable.")
        return 0 if ok else 1
    print("Usage: python -m app.db [init|ping]")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
