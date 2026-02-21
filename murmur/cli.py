from __future__ import annotations

import shutil
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from murmur.config.loader import load_config
from murmur.core.factory import build_audio
from murmur.core.orchestrator import Orchestrator

app = typer.Typer(help="Realtime-first voice keyboard")
console = Console()


def _run_doctor() -> int:
    checks = {
        "wtype": shutil.which("wtype") is not None,
        "ollama": shutil.which("ollama") is not None,
    }

    table = Table(title="Murmur Doctor")
    table.add_column("Component")
    table.add_column("Status")

    for name, ok in checks.items():
        status = "ok" if ok else "missing"
        color = "green" if ok else "red"
        table.add_row(name, f"[{color}]{status}[/{color}]")

    console.print(table)
    return 0 if all(checks.values()) else 1


@app.command("run")
def run(
    config: Annotated[str | None, typer.Option(help="Path to YAML config")] = None,
) -> None:
    loaded = load_config(config)
    orchestrator = Orchestrator(loaded)
    orchestrator.run()


@app.command("doctor")
def doctor() -> None:
    code = _run_doctor()
    if code != 0:
        raise typer.Exit(code=code)


@app.command("devices")
def devices(
    config: Annotated[str | None, typer.Option(help="Path to YAML config")] = None,
) -> None:
    loaded = load_config(config)
    audio = build_audio(loaded)
    rows = audio.list_devices()
    if not rows:
        console.print("[red]No input devices found[/red]")
        raise typer.Exit(code=1)

    table = Table(title="Audio Input Devices")
    table.add_column("Device")
    for row in rows:
        table.add_row(row)
    console.print(table)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
