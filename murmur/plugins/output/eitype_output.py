from __future__ import annotations

import subprocess


class EitypeOutput:
    def emit(self, text: str) -> None:
        if not text:
            return
        subprocess.run(["eitype", text], check=True)

    def backspace(self, count: int) -> None:
        if count <= 0:
            return
        for _ in range(count):
            subprocess.run(["eitype", "-k", "BackSpace"], check=True)
