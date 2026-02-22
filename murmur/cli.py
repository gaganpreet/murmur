from __future__ import annotations

import shutil
import time
from pathlib import Path
from typing import Annotated

import typer
import yaml
from rich.console import Console
from rich.table import Table

from murmur.commit.engine import CommitEngine, CommitPatch
from murmur.config.loader import load_config
from murmur.core.audio_file import iter_wav_chunks
from murmur.core.factory import (
    build_audio,
    build_llm,
    build_output,
    build_stt,
    output_backend_id,
    resolve_output_backend_order,
)
from murmur.core.orchestrator import Orchestrator
from murmur.core.simulate import load_simulation_frames
from murmur.core.speech_gate import SpeechGate
from murmur.core.text_guard import TextGuard
from murmur.core.text_sanitize import filter_control_text, sanitize_transcript_text
from murmur.plugins.output.base import OutputPlugin
from murmur.plugins.output.multi_fallback_output import MultiFallbackOutput
from murmur.plugins.output.stdout_output import StdoutOutput
from murmur.plugins.stt.faster_whisper_stream import FasterWhisperStream

app = typer.Typer(help="Realtime-first voice keyboard")
console = Console()


def _run_doctor() -> int:
    checks = {
        "wtype": shutil.which("wtype") is not None,
        "eitype": shutil.which("eitype") is not None,
        "dotool": shutil.which("dotool") is not None,
        "ydotool": shutil.which("ydotool") is not None,
        "wl-copy": shutil.which("wl-copy") is not None,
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
    output_ok = (
        checks["wtype"]
        or checks["eitype"]
        or checks["dotool"]
        or checks["ydotool"]
        or checks["wl-copy"]
    )
    core_ok = checks["ollama"]
    return 0 if output_ok and core_ok else 1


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


@app.command("setup")
def setup(
    output: Annotated[
        str,
        typer.Option(
            "--output",
            help="Path to write generated config",
        ),
    ] = str(Path.home() / ".config/murmur/config.yaml"),
    audio_device: Annotated[
        str,
        typer.Option("--audio-device", help="Audio device id/name (default = system default)"),
    ] = "default",
    hotkey: Annotated[
        str,
        typer.Option("--hotkey", help="Linux key code for hotkey"),
    ] = "KEY_SCROLLLOCK",
) -> None:
    config_path = Path(output)
    config_path.parent.mkdir(parents=True, exist_ok=True)

    backend_order = resolve_output_backend_order(load_config(None))
    primary_output = "auto"
    if backend_order and backend_order[0] == "stdout":
        primary_output = "stdout"

    generated = {
        "profile": "balanced",
        "input": {
            "hotkey": {
                "enabled": True,
                "key": hotkey,
                "behavior": "press_to_pause",
            },
            "audio": {
                "device": audio_device,
            },
        },
        "output": {
            "engine": primary_output,
            "fallback_clipboard": True,
        },
        "notifications": {
            "enabled": True,
            "on_ready": True,
            "on_error": True,
            "on_start": False,
            "on_stop": False,
            "show_text_preview": False,
        },
    }

    config_path.write_text(yaml.safe_dump(generated, sort_keys=False), encoding="utf-8")

    console.print(f"[green]setup complete[/green] wrote config: {config_path}")
    console.print(f"profile: balanced | output order: {', '.join(backend_order)}")


@app.command("output-backends")
def output_backends(
    config: Annotated[str | None, typer.Option(help="Path to YAML config")] = None,
) -> None:
    loaded = load_config(config)
    order = resolve_output_backend_order(loaded)

    table = Table(title="Output Backend Order")
    table.add_column("Priority")
    table.add_column("Backend")
    for idx, backend in enumerate(order, start=1):
        table.add_row(str(idx), backend)
    console.print(table)


@app.command("output-probe")
def output_probe(
    text: Annotated[
        str,
        typer.Option("--text", help="Probe text to emit into active app/clipboard"),
    ] = "murmur output probe",
    config: Annotated[str | None, typer.Option(help="Path to YAML config")] = None,
) -> None:
    loaded = load_config(config)
    order = resolve_output_backend_order(loaded)
    console.print(f"resolved order: {', '.join(order)}")

    output = build_output(loaded)
    output.emit(text)

    if isinstance(output, MultiFallbackOutput):
        active = output_backend_id(output)
        console.print(f"active backend: {active}")
        if output.last_error:
            console.print(f"last fallback error: {output.last_error}")
    else:
        console.print(f"active backend: {output_backend_id(output)}")


def _apply_patch(output: OutputPlugin, patch: CommitPatch) -> None:
    safe_text = filter_control_text(patch.text)
    if patch.backspaces > 0:
        output.backspace(patch.backspaces)
    if safe_text:
        output.emit(safe_text)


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


@app.command("transcribe-file")
def transcribe_file(
    audio_file: Annotated[
        str,
        typer.Option("--audio-file", help="Path to WAV/MP3/M4A file", show_default=False),
    ],
    disable_llm: Annotated[
        bool,
        typer.Option("--disable-llm", help="Skip LLM rewrite"),
    ] = False,
    config: Annotated[str | None, typer.Option(help="Path to YAML config")] = None,
) -> None:
    loaded = load_config(config)
    partial_model = loaded.stt.partial_model or loaded.stt.model
    final_model = loaded.stt.final_model or loaded.stt.model
    console.print(
        f"[cyan]transcribe-file[/cyan] partial_model={partial_model} "
        f"final_model={final_model} device={loaded.stt.device}"
    )
    stt = build_stt(loaded)
    if not isinstance(stt, FasterWhisperStream):
        console.print("[red]transcribe-file currently supports faster_whisper only[/red]")
        raise typer.Exit(code=2)

    llm = build_llm(loaded)
    raw = stt.transcribe_file(audio_file)
    raw = sanitize_transcript_text(raw)
    if not raw:
        console.print("[yellow]No speech detected in file[/yellow]")
        raise typer.Exit(code=1)

    cleaned = raw
    if not disable_llm and loaded.llm.engine != "passthrough" and loaded.llm.mode != "off":
        cleaned = llm.rewrite(raw, loaded.llm.prompt, loaded.llm.timeout_ms)

    table = Table(title="Transcription Result")
    table.add_column("Stage")
    table.add_column("Text")
    table.add_row("raw", raw)
    table.add_row("cleaned", cleaned)
    console.print(table)


@app.command("replay-file")
def replay_file(
    audio_file: Annotated[
        str,
        typer.Option("--audio-file", help="Path to WAV file", show_default=False),
    ],
    realtime_sleep: Annotated[
        bool,
        typer.Option("--realtime-sleep/--no-realtime-sleep", help="Sleep between chunks"),
    ] = False,
    disable_llm: Annotated[
        bool,
        typer.Option("--disable-llm", help="Skip LLM rewrite"),
    ] = False,
    config: Annotated[str | None, typer.Option(help="Path to YAML config")] = None,
) -> None:
    loaded = load_config(config)
    partial_model = loaded.stt.partial_model or loaded.stt.model
    final_model = loaded.stt.final_model or loaded.stt.model
    console.print(
        f"[cyan]replay-file[/cyan] loading STT partial_model={partial_model} "
        f"final_model={final_model} device={loaded.stt.device}"
    )
    stt = build_stt(loaded)
    llm = build_llm(loaded)
    output = build_output(loaded)
    commit_engine = CommitEngine(loaded.realtime)

    chunks = iter_wav_chunks(
        file_path=audio_file,
        target_sample_rate=loaded.input.audio.sample_rate,
        chunk_ms=loaded.input.audio.chunk_ms,
    )
    if not chunks:
        console.print("[yellow]No audio frames loaded from file[/yellow]")
        raise typer.Exit(code=1)

    approx_s = len(chunks) * (loaded.input.audio.chunk_ms / 1000.0)
    console.print(
        f"[cyan]replay-file[/cyan] frames={len(chunks)} "
        f"chunk_ms={loaded.input.audio.chunk_ms} audio_seconds~={approx_s:.1f}"
    )
    console.print(f"[cyan]replay-file[/cyan] output_backend={output_backend_id(output)}")

    console.print("[cyan]replay-file[/cyan] warming STT model (first run may take a while)")
    stt.reset()
    stt.warmup()
    console.print("[cyan]replay-file[/cyan] warmup complete")

    speech_gate = SpeechGate(
        base_threshold=loaded.realtime.silence_rms_threshold,
        ratio_threshold=loaded.realtime.speech_ratio_threshold,
        noise_floor_alpha=loaded.realtime.noise_floor_alpha,
        hangover_ms=loaded.realtime.speech_hangover_ms,
    )
    text_guard = TextGuard()

    pending_partial: str | None = None
    last_patch = time.monotonic()
    had_activity = False
    finalized = 0
    emitted_patch_in_segment = False

    for idx, chunk in enumerate(chunks, start=1):
        loop_started = time.monotonic()
        now = loop_started
        now_ms = int(now * 1000)
        rms = float(abs(chunk).mean())
        speaking = speech_gate.update(rms=rms, now_ms=now_ms)

        partial = stt.ingest(chunk)
        if partial:
            partial = sanitize_transcript_text(partial)
            partial = text_guard.filter(partial)
        can_accept_partial = speaking or had_activity
        if partial and can_accept_partial:
            pending_partial = partial
            had_activity = True

        refined = stt.refine(
            now_monotonic=now,
            interval_ms=loaded.realtime.accuracy_refresh_ms,
            min_audio_ms=loaded.realtime.accuracy_min_audio_ms,
        )
        if refined:
            refined = sanitize_transcript_text(refined)
            refined = text_guard.filter(refined)
        if refined and can_accept_partial:
            pending_partial = refined
            had_activity = True

        patch_interval_s = loaded.realtime.patch_interval_ms / 1000.0
        force_first_patch = pending_partial is not None and not emitted_patch_in_segment
        if pending_partial is not None and (
            force_first_patch or now - last_patch >= patch_interval_s
        ):
            patch = commit_engine.update_partial(pending_partial)
            _apply_patch(output, patch)
            pending_partial = None
            last_patch = now
            emitted_patch_in_segment = True

        silence_ms = speech_gate.silence_ms(now_ms)
        if had_activity and (not speaking) and silence_ms >= loaded.realtime.finalize_on_silence_ms:
            if pending_partial is not None:
                patch = commit_engine.update_partial(pending_partial)
                _apply_patch(output, patch)
                pending_partial = None

            text = stt.finalize()
            text = sanitize_transcript_text(text)
            if text:
                if (
                    not disable_llm
                    and loaded.llm.engine != "passthrough"
                    and loaded.llm.mode != "off"
                ):
                    text = llm.rewrite(text, loaded.llm.prompt, loaded.llm.timeout_ms)
                patch = commit_engine.flush_final(text)
                _apply_patch(output, patch)
                finalized += 1
            stt.reset()
            commit_engine.reset()
            had_activity = False
            emitted_patch_in_segment = False
            text_guard = TextGuard()

        if realtime_sleep:
            chunk_s = loaded.input.audio.chunk_ms / 1000.0
            elapsed = time.monotonic() - loop_started
            remaining = chunk_s - elapsed
            if remaining > 0:
                time.sleep(remaining)

        if idx % 80 == 0:
            console.print(
                f"[dim]replay[/dim] frames={idx}/{len(chunks)} rms={rms:.4f} "
                f"noise_floor={speech_gate.noise_floor:.4f} speaking={speaking} silence_ms={silence_ms}"
            )

    if pending_partial is not None:
        patch = commit_engine.update_partial(pending_partial)
        _apply_patch(output, patch)

    final_text = stt.finalize()
    final_text = sanitize_transcript_text(final_text)
    if final_text:
        if not disable_llm and loaded.llm.engine != "passthrough" and loaded.llm.mode != "off":
            final_text = llm.rewrite(final_text, loaded.llm.prompt, loaded.llm.timeout_ms)
        patch = commit_engine.flush_final(final_text)
        _apply_patch(output, patch)
        finalized += 1
        emitted_patch_in_segment = False

    console.print()
    console.print(
        f"[green]replay complete[/green] frames={len(chunks)} finalized_segments={finalized}"
    )


def main() -> None:
    app()


if __name__ == "__main__":
    main()
