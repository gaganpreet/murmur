from __future__ import annotations

from typing import Protocol

import numpy as np


class AudioPlugin(Protocol):
    def start(self) -> None: ...

    def stop(self) -> None: ...

    def read_chunk(self, timeout_s: float) -> np.ndarray | None: ...

    def list_devices(self) -> list[str]: ...
