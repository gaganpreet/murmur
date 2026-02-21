from __future__ import annotations

import subprocess


class ClipboardOutput:
    def emit(self, text: str) -> None:
        if not text:
            return
        subprocess.run(["wl-copy"], input=text, text=True, check=True)

    def backspace(self, count: int) -> None:
        del count
