from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class PartialTranscriptEvent:
    text: str
    timestamp_ms: int


@dataclass(slots=True)
class FinalTranscriptEvent:
    text: str
    timestamp_ms: int
