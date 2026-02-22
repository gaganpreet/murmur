from __future__ import annotations


class TextGuard:
    def __init__(self) -> None:
        self._in_system_block = False

    def filter(self, text: str) -> str:
        if not text:
            return ""

        lower = text.lower()
        if self._in_system_block:
            end_tag = "</system-reminder>"
            end_idx = lower.find(end_tag)
            if end_idx == -1:
                return ""
            self._in_system_block = False
            remainder = text[end_idx + len(end_tag) :]
            return self.filter(remainder)

        start_tag = "<system-reminder>"
        start_idx = lower.find(start_tag)
        if start_idx != -1:
            self._in_system_block = True
            prefix = text[:start_idx]
            return self.filter(prefix)

        banned_fragments = (
            "operational mode has changed",
            "you are no longer in read-only mode",
            "you are permitted to make file changes",
            "utilize your arsenal of tools",
        )
        lowered = text.lower()
        if any(fragment in lowered for fragment in banned_fragments):
            return ""

        return text
