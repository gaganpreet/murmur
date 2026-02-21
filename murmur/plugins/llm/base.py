from __future__ import annotations

from typing import Protocol


class LlmPlugin(Protocol):
    def rewrite(self, text: str, prompt: str, timeout_ms: int) -> str: ...
