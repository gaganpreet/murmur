from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from murmur.plugins.output.base import OutputPlugin


@dataclass
class MultiFallbackOutput:
    outputs: list[tuple[str, OutputPlugin]]

    def __post_init__(self) -> None:
        self._active_index = 0
        self._active_backend_name = self.outputs[0][0] if self.outputs else ""
        self._last_error = ""
        self._reporter: Callable[[str], None] | None = None

    def emit(self, text: str) -> None:
        if not text:
            return
        if not self.outputs:
            raise RuntimeError("No output backends configured")

        for offset in range(len(self.outputs)):
            idx = (self._active_index + offset) % len(self.outputs)
            name, backend = self.outputs[idx]
            try:
                backend.emit(text)
            except Exception as exc:
                self._last_error = f"{name}: {exc}"
                continue
            if idx != self._active_index:
                previous_name = self.outputs[self._active_index][0]
                if self._reporter is not None:
                    self._reporter(
                        f"output fallback: {previous_name} -> {name} ({self._last_error})"
                    )
            self._active_index = idx
            self._active_backend_name = name
            return

        raise RuntimeError("All output backends failed")

    def backspace(self, count: int) -> None:
        if count <= 0 or not self.outputs:
            return
        _, backend = self.outputs[self._active_index]
        try:
            backend.backspace(count)
        except Exception:
            return

    @property
    def active_backend_name(self) -> str:
        return self._active_backend_name

    @property
    def last_error(self) -> str:
        return self._last_error

    @property
    def preferred_backend_name(self) -> str:
        if not self.outputs:
            return ""
        return self.outputs[0][0]

    def set_reporter(self, reporter: Callable[[str], None] | None) -> None:
        self._reporter = reporter
