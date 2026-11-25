"""Decide what a provider error means for the pass rate.

A temporary problem (the provider was busy, broke or could not be reached) says nothing
about the agent, so after the retries are used up it may be left out of the second pass
rate. Any other HTTP error, such as 400 or 401, usually means our request or our key is
wrong. That is ours to fix, so it counts as a failure.
"""

import re
from typing import Any

# Waits before retry 1 and retry 2 when the provider has a temporary problem.
RETRY_WAITS = (10, 30)

# Temporary: "slow down" (429), an internal error (500), "busy" (503), a deadline that ran
# out (504), Claude's "overloaded" (529), or a network timeout or connection error.
# Only the start of the reason counts, before its first colon. Text inside the provider's
# message, such as "at most 500 characters", must not change the answer.
_TEMPORARY = re.compile(
    r"^[^:]*\(HTTP (429|500|503|504)\b"
    r"|^Claude[^:]*\(HTTP 529\b"
    r"|^(Gemini|Claude) network error \("
)


def is_temporary(error: str | None) -> bool:
    return bool(_TEMPORARY.search(error or ""))


def provider_error_kind(row: dict[str, Any]) -> str | None:
    """For one results.jsonl row:

    - None: the run did not end with failed_provider_error
    - "excluded": temporary, and still failing after every retry
    - "rejected": not temporary, so it counts as a failure
    - "not_retried": temporary, but the retries were not used up, so it counts as a
      failure. Only reports written before that error was retried hold such rows.
    """
    result = row["result"]
    if result is None or result["status"] != "failed_provider_error":
        return None
    if not is_temporary(result["error"]):
        return "rejected"
    return "excluded" if row.get("retries", 0) >= len(RETRY_WAITS) else "not_retried"
