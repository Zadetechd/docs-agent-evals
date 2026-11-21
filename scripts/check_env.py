"""Refuse to go on if the database settings point anywhere but this machine.

WHY: tests and ingestion write to the database. A wrong .env must never let them
touch a shared or remote database. This script prints only a pass or fail line,
never a connection string.
"""

import sys
from urllib.parse import urlparse

from app.config import get_settings

LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


def main() -> int:
    settings = get_settings()
    urls = {
        "DATABASE_URL": str(settings.database_url),
        "READER_DATABASE_URL": str(settings.reader_database_url),
    }
    bad = [name for name, url in urls.items() if urlparse(url).hostname not in LOCAL_HOSTS]
    if bad:
        print(f"Refusing to run: {', '.join(bad)} does not point at a local database.")
        return 1
    print("Environment check passed: both database URLs are local.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
