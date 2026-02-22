from __future__ import annotations

import subprocess


class DotoolOutput:
    def emit(self, text: str) -> None:
        if not text:
            return
        normalized = text.replace("\r", " ").replace("\n", " ")
        leading_spaces = len(normalized) - len(normalized.lstrip(" "))
        body = normalized.lstrip(" ")

        parts: list[str] = []
        if leading_spaces > 0:
            parts.extend("key space" for _ in range(leading_spaces))
        if body:
            parts.append(f"type {body}")

        if not parts:
            return
        command_script = "\n".join(parts) + "\n"
        subprocess.run(["dotool"], input=command_script, text=True, check=True)

    def backspace(self, count: int) -> None:
        if count <= 0:
            return
        command_script = "".join("key BackSpace\n" for _ in range(count))
        subprocess.run(["dotool"], input=command_script, text=True, check=True)
