from __future__ import annotations

import re

_TAG_RE = re.compile(r"<[^>]+>")
_SYSTEM_BLOCK_RE = re.compile(
    r"<system-reminder>.*?</system-reminder>",
    flags=re.IGNORECASE | re.DOTALL,
)
_SYSTEM_OPEN_RE = re.compile(r"<system-reminder>.*", flags=re.IGNORECASE | re.DOTALL)
_PUNCT_GAP_RE = re.compile(r"([.!?])([A-Za-z])")
_BANNED_FRAGMENTS = (
    "system-reminder",
    "operational mode has changed",
    "you are no longer in read-only mode",
    "you are permitted to make file changes",
    "utilize your arsenal of tools",
)


def filter_control_text(text: str) -> str:
    candidate = _SYSTEM_BLOCK_RE.sub("", text)
    candidate = _SYSTEM_OPEN_RE.sub("", candidate)
    lowered = candidate.lower()
    if any(fragment in lowered for fragment in _BANNED_FRAGMENTS):
        return ""
    return candidate


def sanitize_transcript_text(text: str) -> str:
    candidate = filter_control_text(text).strip()
    if not candidate:
        return ""

    candidate = _TAG_RE.sub("", candidate)

    lines = [line.strip() for line in candidate.splitlines()]
    filtered = [line for line in lines if line]
    normalized = " ".join(filtered).strip()
    return _PUNCT_GAP_RE.sub(r"\1 \2", normalized)
