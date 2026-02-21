from __future__ import annotations

from typing import Protocol


class InputPlugin(Protocol):
    def start(self) -> None: ...

    def stop(self) -> None: ...

    def is_paused(self) -> bool: ...
