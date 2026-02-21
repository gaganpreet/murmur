from __future__ import annotations

from dataclasses import dataclass

from murmur.config.schema import RealtimeConfig


def _common_prefix_len(a: str, b: str) -> int:
    limit = min(len(a), len(b))
    idx = 0
    while idx < limit and a[idx] == b[idx]:
        idx += 1
    return idx


@dataclass
class CommitPatch:
    backspaces: int
    text: str


@dataclass
class CommitEngine:
    config: RealtimeConfig

    def __post_init__(self) -> None:
        self._committed = ""
        self._live_tail = ""
        self._last_partial = ""

    def update_partial(self, partial: str) -> CommitPatch:
        cleaned = partial.strip()
        if len(cleaned) < self.config.min_commit_chars:
            self._last_partial = cleaned
            return CommitPatch(backspaces=0, text="")

        prefix_len = _common_prefix_len(self._last_partial, cleaned)
        stability = prefix_len / max(len(cleaned), 1)
        if stability < self.config.stability_threshold and self._last_partial:
            return CommitPatch(backspaces=0, text="")

        self._last_partial = cleaned
        candidate_committed = self._split_committable(cleaned)
        candidate_live_tail = cleaned[len(candidate_committed) :]

        if len(candidate_live_tail) > self.config.max_live_tail_chars:
            keep = self.config.max_live_tail_chars
            shift = len(candidate_live_tail) - keep
            candidate_committed += candidate_live_tail[:shift]
            candidate_live_tail = candidate_live_tail[shift:]

        previous_full = self._committed + self._live_tail
        next_full = candidate_committed + candidate_live_tail
        prefix = _common_prefix_len(previous_full, next_full)
        backspaces = len(previous_full) - prefix
        if backspaces > self.config.max_backspaces_per_patch:
            return CommitPatch(backspaces=0, text="")

        patch_text = next_full[prefix:]
        self._committed = candidate_committed
        self._live_tail = candidate_live_tail
        return CommitPatch(backspaces=backspaces, text=patch_text)

    def flush_final(self, text: str) -> CommitPatch:
        cleaned = text.strip()
        previous_full = self._committed + self._live_tail
        prefix = _common_prefix_len(previous_full, cleaned)
        backspaces = len(previous_full) - prefix
        patch_text = cleaned[prefix:]
        self._committed = cleaned
        self._live_tail = ""
        self._last_partial = cleaned
        return CommitPatch(backspaces=backspaces, text=patch_text)

    def reset(self) -> None:
        self._committed = ""
        self._live_tail = ""
        self._last_partial = ""

    @staticmethod
    def _split_committable(text: str) -> str:
        boundary = text.rfind(" ")
        if boundary <= 0:
            return ""
        return text[: boundary + 1]
