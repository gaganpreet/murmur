from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass(slots=True)
class SessionMetrics:
    session_id: str
    started_at: float = field(default_factory=time.perf_counter)
    first_token_at: float | None = None
    finalized_at: float | None = None
    emitted_at: float | None = None

    def mark_first_token(self) -> None:
        if self.first_token_at is None:
            self.first_token_at = time.perf_counter()

    def mark_finalized(self) -> None:
        self.finalized_at = time.perf_counter()

    def mark_emitted(self) -> None:
        self.emitted_at = time.perf_counter()

    def first_token_latency_ms(self) -> int | None:
        if self.first_token_at is None:
            return None
        return int((self.first_token_at - self.started_at) * 1000)

    def finalize_latency_ms(self) -> int | None:
        if self.finalized_at is None:
            return None
        return int((self.finalized_at - self.started_at) * 1000)

    def end_to_end_ms(self) -> int | None:
        if self.emitted_at is None:
            return None
        return int((self.emitted_at - self.started_at) * 1000)
