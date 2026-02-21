from __future__ import annotations

import shutil
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from murmur.commit.engine import CommitEngine, CommitPatch
from murmur.config.loader import load_config
from murmur.core.factory import build_audio, build_llm
from murmur.core.orchestrator import Orchestrator
from murmur.core.simulate import load_simulation_frames
from murmur.plugins.output.stdout_output import StdoutOutput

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


def _apply_patch(output: StdoutOutput, patch: CommitPatch) -> None:
    if patch.backspaces > 0:
        output.backspace(patch.backspaces)
    if patch.text:
        output.emit(patch.text)


@app.command("simulate")
def simulate(
    partial: Annotated[
        list[str] | None,
        typer.Option(
            "--partial",
            help="Partial transcript frame; pass multiple times in time order",
        ),
    ] = None,
    final_text: Annotated[
        str | None,
        typer.Option("--final-text", help="Final transcript to flush at end"),
    ] = None,
    frames_file: Annotated[
        str | None,
        typer.Option(
            "--frames-file",
            help="YAML/JSON file with keys: partial (list[str]) and final_text (str)",
        ),
    ] = None,
    disable_llm: Annotated[
        bool,
        typer.Option("--disable-llm", help="Skip LLM rewrite in simulation"),
    ] = False,
    config: Annotated[str | None, typer.Option(help="Path to YAML config")] = None,
) -> None:
    loaded = load_config(config)
    commit_engine = CommitEngine(loaded.realtime)
    llm = build_llm(loaded)
    output = StdoutOutput()

    partial_frames: list[str] = []
    file_final_text: str | None = None
    if frames_file is not None:
        frames = load_simulation_frames(frames_file)
        partial_frames.extend(frames.partial)
        file_final_text = frames.final_text

    partial_frames.extend(partial or [])

    if not partial_frames and final_text is None and file_final_text is None:
        console.print("[yellow]No frames provided. Use --partial and/or --final-text.[/yellow]")
        raise typer.Exit(code=1)

    table = Table(title="Simulation Frames")
    table.add_column("Step")
    table.add_column("Backspaces")
    table.add_column("Text")

    for idx, frame in enumerate(partial_frames, start=1):
        patch = commit_engine.update_partial(frame)
        _apply_patch(output, patch)
        table.add_row(f"partial:{idx}", str(patch.backspaces), patch.text or "-")

    final_candidate = final_text if final_text is not None else file_final_text
    if final_candidate is None and partial_frames:
        final_candidate = partial_frames[-1]

    if final_candidate is not None:
        cleaned = final_candidate
        llm_enabled = (
            not disable_llm and loaded.llm.engine != "passthrough" and loaded.llm.mode != "off"
        )
        sentence_gate_ok = loaded.llm.mode != "sentence_end" or cleaned.rstrip().endswith(
            (".", "!", "?")
        )
        if llm_enabled and sentence_gate_ok:
            cleaned = llm.rewrite(
                cleaned,
                loaded.llm.prompt,
                loaded.llm.timeout_ms,
            )

        patch = commit_engine.flush_final(cleaned)
        _apply_patch(output, patch)
        table.add_row("final", str(patch.backspaces), patch.text or "-")

    console.print()
    console.print(table)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
