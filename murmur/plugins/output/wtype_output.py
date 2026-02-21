from __future__ import annotations

import subprocess


class WtypeOutput:
    def emit(self, text: str) -> None:
        if not text:
            return
        subprocess.run(["wtype", text], check=False)

    def backspace(self, count: int) -> None:
        if count <= 0:
            return
        command = ["wtype"]
        for _ in range(count):
            command.extend(["-k", "BackSpace"])
        subprocess.run(command, check=False)
