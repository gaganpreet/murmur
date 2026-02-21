from __future__ import annotations

from dataclasses import dataclass

from murmur.plugins.output.base import OutputPlugin


@dataclass
class ResilientOutput:
    primary: OutputPlugin
    fallback: OutputPlugin | None = None

    def emit(self, text: str) -> None:
        if not text:
            return
        try:
            self.primary.emit(text)
        except Exception:
            if self.fallback is None:
                raise
            self.fallback.emit(text)

    def backspace(self, count: int) -> None:
        if count <= 0:
            return
        try:
            self.primary.backspace(count)
        except Exception:
            return
