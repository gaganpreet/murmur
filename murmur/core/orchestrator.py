from __future__ import annotations

import time
from dataclasses import dataclass, field
from uuid import uuid4

from murmur.commit.engine import CommitEngine, CommitPatch
from murmur.config.schema import AppConfig
from murmur.core.factory import (
    build_audio,
    build_input,
    build_llm,
    build_output,
    build_stt,
    output_backend_id,
    resolve_output_backend_order,
)
from murmur.core.metrics import SessionMetrics
from murmur.core.notify import Notifier
from murmur.core.speech_gate import SpeechGate
from murmur.core.text_guard import TextGuard
from murmur.core.text_sanitize import filter_control_text, sanitize_transcript_text
from murmur.plugins.audio.base import AudioPlugin
from murmur.plugins.input.base import InputPlugin
from murmur.plugins.llm.base import LlmPlugin
from murmur.plugins.output.base import OutputPlugin
from murmur.plugins.output.multi_fallback_output import MultiFallbackOutput
from murmur.plugins.stt.base import SttPlugin
from rich.console import Console

console = Console()


@dataclass(slots=True)
class RuntimeComponents:
    input: InputPlugin
    audio: AudioPlugin
    stt: SttPlugin
    llm: LlmPlugin
    output: OutputPlugin
    commit_engine: CommitEngine
    metrics: SessionMetrics = field(default_factory=lambda: SessionMetrics(session_id="startup"))


class Orchestrator:
    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self._session_live = False
        self._notifier = Notifier(config.notifications)
        self._debug_logs = str(config.runtime.log_level).lower() == "debug"
        self._components = RuntimeComponents(
            input=build_input(config),
            audio=build_audio(config),
            stt=build_stt(config),
            llm=build_llm(config),
            output=build_output(config),
            commit_engine=CommitEngine(config.realtime),
        )
        if isinstance(self._components.output, MultiFallbackOutput):
            self._components.output.set_reporter(self._report_output_event)

    def run(self) -> None:
        mode = self._config.mode
        chain = ",".join(resolve_output_backend_order(self._config))
        console.print(f"[green]murmur started[/green] mode={mode} profile={self._config.profile}")
        console.print(f"output backend selected: {self._output_backend_label()} (chain: {chain})")
        console.print("toggle hotkey to start/stop capture, Ctrl+C to stop")

        self._components.input.start()
        self._components.stt.warmup()

        was_paused = self._components.input.is_paused()
        audio_started = False
        if not was_paused:
            self._components.audio.start()
            audio_started = True
            self._start_session()

        chunk_count = 0
        had_transcript_activity = False
        pending_partial: str | None = None
        last_patch_at = time.monotonic()
        emitted_patch_in_session = False
        text_guard = TextGuard()
        speech_gate = SpeechGate(
            base_threshold=self._config.realtime.silence_rms_threshold,
            ratio_threshold=self._config.realtime.speech_ratio_threshold,
            noise_floor_alpha=self._config.realtime.noise_floor_alpha,
            hangover_ms=self._config.realtime.speech_hangover_ms,
        )
        last_report = time.monotonic()
        try:
            while True:
                now = time.monotonic()
                now_ms = int(now * 1000)
                paused = self._components.input.is_paused()

                if paused and not was_paused:
                    pending_partial = self._drain_audio_tail(pending_partial, text_guard)
                    self._flush_pending_partial(pending_partial)
                    pending_partial = None
                    self._finalize_session()
                    self._notifier.recording_stopped()
                    if audio_started:
                        self._components.audio.stop()
                        audio_started = False
                    had_transcript_activity = False
                if (not paused) and was_paused:
                    if not audio_started:
                        self._components.audio.start()
                        audio_started = True
                    self._start_session()
                    self._notifier.recording_started()
                    had_transcript_activity = False
                    pending_partial = None
                    last_patch_at = now
                    emitted_patch_in_session = False
                    text_guard = TextGuard()
                    speech_gate = SpeechGate(
                        base_threshold=self._config.realtime.silence_rms_threshold,
                        ratio_threshold=self._config.realtime.speech_ratio_threshold,
                        noise_floor_alpha=self._config.realtime.noise_floor_alpha,
                        hangover_ms=self._config.realtime.speech_hangover_ms,
                    )
                was_paused = paused

                if paused:
                    continue

                chunk = self._components.audio.read_chunk(timeout_s=0.2)
                if chunk is None:
                    continue

                chunk_count += 1
                rms = float(abs(chunk).mean())
                is_speaking = speech_gate.update(rms=rms, now_ms=now_ms)
                partial = self._components.stt.ingest(chunk)
                if partial:
                    partial = sanitize_transcript_text(partial)
                    partial = text_guard.filter(partial)
                can_accept_partial = is_speaking or had_transcript_activity
                if partial and can_accept_partial:
                    self._components.metrics.mark_first_token()
                    pending_partial = partial
                    had_transcript_activity = True

                refined = self._components.stt.refine(
                    now_monotonic=now,
                    interval_ms=self._config.realtime.accuracy_refresh_ms,
                    min_audio_ms=self._config.realtime.accuracy_min_audio_ms,
                )
                if refined:
                    refined = sanitize_transcript_text(refined)
                    refined = text_guard.filter(refined)
                if refined and can_accept_partial:
                    pending_partial = refined
                    had_transcript_activity = True

                patch_interval_s = self._config.realtime.patch_interval_ms / 1000.0
                force_first_patch = pending_partial is not None and not emitted_patch_in_session
                if pending_partial is not None and (
                    force_first_patch or now - last_patch_at >= patch_interval_s
                ):
                    patch = self._components.commit_engine.update_partial(pending_partial)
                    self._apply_patch(patch)
                    pending_partial = None
                    last_patch_at = now
                    emitted_patch_in_session = True

                silence_ms = speech_gate.silence_ms(now_ms)
                if (
                    had_transcript_activity
                    and not is_speaking
                    and silence_ms >= self._config.realtime.finalize_on_silence_ms
                ):
                    self._flush_pending_partial(pending_partial)
                    pending_partial = None
                    self._finalize_session()
                    self._start_session()
                    had_transcript_activity = False
                    last_patch_at = now
                    emitted_patch_in_session = False
                    text_guard = TextGuard()
                    speech_gate = SpeechGate(
                        base_threshold=self._config.realtime.silence_rms_threshold,
                        ratio_threshold=self._config.realtime.speech_ratio_threshold,
                        noise_floor_alpha=self._config.realtime.noise_floor_alpha,
                        hangover_ms=self._config.realtime.speech_hangover_ms,
                    )

                if self._debug_logs and now - last_report >= 1.0:
                    latency = self._components.metrics.first_token_latency_ms()
                    console.print(
                        f"[dim]capturing[/dim] chunks={chunk_count} "
                        f"avg_abs={rms:.4f} noise_floor={speech_gate.noise_floor:.4f} "
                        f"speaking={is_speaking} first_token_ms={latency} silence_ms={silence_ms}"
                    )
                    last_report = now
        except KeyboardInterrupt:
            console.print("[yellow]stopping murmur[/yellow]")
        except Exception as exc:
            self._notifier.error(str(exc))
            raise
        finally:
            if self._session_live:
                pending_partial = self._drain_audio_tail(pending_partial, text_guard)
                self._flush_pending_partial(pending_partial)
                self._finalize_session()
                self._notifier.recording_stopped()
            if audio_started:
                self._components.audio.stop()
            self._components.input.stop()

    def _start_session(self) -> None:
        session_id = str(uuid4())[:8]
        self._components.metrics = SessionMetrics(session_id=session_id)
        self._components.stt.reset()
        self._components.commit_engine.reset()
        self._session_live = True
        console.print(f"[cyan]session {session_id} started[/cyan]")

    def _finalize_session(self) -> None:
        final_text = sanitize_transcript_text(self._components.stt.finalize())
        if not final_text:
            self._components.stt.reset()
            self._components.commit_engine.reset()
            self._session_live = False
            return

        cleaned = self._maybe_rewrite(final_text)
        patch = self._components.commit_engine.flush_final(cleaned)
        self._apply_patch(patch)
        self._notifier.transcription_ready(cleaned)
        self._components.metrics.mark_finalized()
        self._components.metrics.mark_emitted()

        total_ms = self._components.metrics.end_to_end_ms()
        session_id = self._components.metrics.session_id
        console.print(f"[green]session {session_id} finalized[/green] total_ms={total_ms}")

        self._components.stt.reset()
        self._components.commit_engine.reset()
        self._session_live = False

    def _apply_patch(self, patch: CommitPatch) -> None:
        safe_text = filter_control_text(patch.text)
        if patch.backspaces > 0:
            self._components.output.backspace(patch.backspaces)
        if safe_text:
            self._components.output.emit(safe_text)

    def _maybe_rewrite(self, text: str) -> str:
        mode = self._config.llm.mode
        if self._config.llm.engine == "passthrough" or mode == "off":
            return text
        if mode == "sentence_end" and not text.rstrip().endswith((".", "!", "?")):
            return text
        return self._components.llm.rewrite(
            text,
            self._config.llm.prompt,
            self._config.llm.timeout_ms,
        )

    def _flush_pending_partial(self, pending_partial: str | None) -> None:
        if pending_partial is None:
            return
        patch = self._components.commit_engine.update_partial(pending_partial)
        self._apply_patch(patch)

    def _drain_audio_tail(self, pending_partial: str | None, text_guard: TextGuard) -> str | None:
        drain_ms = self._config.realtime.stop_drain_ms
        if drain_ms <= 0:
            return pending_partial

        deadline = time.monotonic() + (drain_ms / 1000.0)
        while time.monotonic() < deadline:
            chunk = self._components.audio.read_chunk(timeout_s=0.03)
            if chunk is None:
                continue
            partial = self._components.stt.ingest(chunk)
            if not partial:
                continue
            partial = sanitize_transcript_text(partial)
            partial = text_guard.filter(partial)
            if partial:
                pending_partial = partial

        return pending_partial

    def _output_backend_label(self) -> str:
        return output_backend_id(self._components.output)

    @staticmethod
    def _report_output_event(message: str) -> None:
        console.print(f"[yellow]{message}[/yellow]")
