from __future__ import annotations

from typing import Protocol

import numpy as np


class SttPlugin(Protocol):
    def warmup(self) -> None: ...

    def ingest(self, chunk: np.ndarray) -> str | None: ...

    def refine(self, now_monotonic: float, interval_ms: int, min_audio_ms: int) -> str | None: ...

    def finalize(self) -> str: ...

    def reset(self) -> None: ...
