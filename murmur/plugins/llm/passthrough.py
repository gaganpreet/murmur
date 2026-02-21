from __future__ import annotations


class PassthroughLlm:
    def rewrite(self, text: str, prompt: str, timeout_ms: int) -> str:
        del prompt
        del timeout_ms
        return text
