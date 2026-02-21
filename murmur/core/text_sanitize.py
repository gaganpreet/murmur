from __future__ import annotations

import re

_TAG_RE = re.compile(r"<[^>]+>")
_SYSTEM_BLOCK_RE = re.compile(
    r"<system-reminder>.*?</system-reminder>",
    flags=re.IGNORECASE | re.DOTALL,
)


def sanitize_transcript_text(text: str) -> str:
    candidate = text.strip()
    if not candidate:
        return ""

    candidate = _SYSTEM_BLOCK_RE.sub("", candidate)
    candidate = _TAG_RE.sub("", candidate)
    lowered = candidate.lower()
    if "operational mode has changed" in lowered:
        return ""

    lines = [line.strip() for line in candidate.splitlines()]
    filtered = [line for line in lines if line]
    return " ".join(filtered).strip()
