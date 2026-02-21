from __future__ import annotations

from rich.console import Console

console = Console()


class StdoutOutput:
    def emit(self, text: str) -> None:
        console.print(text, end="", highlight=False, soft_wrap=False)

    def backspace(self, count: int) -> None:
        if count <= 0:
            return
        console.print(f"[dim]<bksp:{count}>[/dim]", end="", highlight=False)
