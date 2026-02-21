from __future__ import annotations

from typing import Protocol


class OutputPlugin(Protocol):
    def emit(self, text: str) -> None: ...

    def backspace(self, count: int) -> None: ...
