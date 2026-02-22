from __future__ import annotations

import subprocess


class YdotoolOutput:
    def emit(self, text: str) -> None:
        if not text:
            return
        subprocess.run(["ydotool", "type", text], check=True)

    def backspace(self, count: int) -> None:
        if count <= 0:
            return
        command = ["ydotool", "key"]
        for _ in range(count):
            command.extend(["14:1", "14:0"])
        subprocess.run(command, check=True)
