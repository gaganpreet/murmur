from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class HotkeyConfig:
    enabled: bool = True
    key: str = "KEY_CAPSLOCK"
    behavior: str = "press_to_pause"


@dataclass(slots=True)
class AudioConfig:
    backend: str = "sounddevice"
    device: str = "default"
    sample_rate: int = 16000
    channels: int = 1
    chunk_ms: int = 30
    preroll_ms: int = 250


@dataclass(slots=True)
class InputConfig:
    engine: str = "evdev"
    hotkey: HotkeyConfig = field(default_factory=HotkeyConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)


@dataclass(slots=True)
class SttConfig:
    engine: str = "faster_whisper"
    model: str = "small.en"
    partial_model: str | None = None
    final_model: str | None = None
    device: str = "cuda"
    compute_type: str = "float16"
    language: str = "en"
    vad_filter: bool = False
    partial_interval_ms: int = 400
    min_partial_audio_ms: int = 700
    partial_window_s: float = 8.0
    no_speech_threshold: float = 0.6
    log_prob_threshold: float = -1.0
    compression_ratio_threshold: float = 2.4
    beam_size_final: int = 4
    beam_size_partial: int = 1


@dataclass(slots=True)
class RealtimeConfig:
    commit_policy: str = "stability_gated"
    stability_threshold: float = 0.86
    min_commit_chars: int = 6
    max_live_tail_chars: int = 32
    max_backspaces_per_patch: int = 24
    finalize_on_silence_ms: int = 700
    sentence_boundary_finalize: bool = True
    patch_interval_ms: int = 350
    freeze_on_focus_change: bool = True
    silence_rms_threshold: float = 0.008
    speech_ratio_threshold: float = 2.2
    noise_floor_alpha: float = 0.03
    speech_hangover_ms: int = 350
    accuracy_refresh_ms: int = 0
    accuracy_min_audio_ms: int = 2500
    stop_drain_ms: int = 320


@dataclass(slots=True)
class LlmConfig:
    engine: str = "ollama"
    model: str = "phi3:mini"
    mode: str = "pause_only"
    timeout_ms: int = 1600
    prompt: str = (
        "Clean up dictated text. Fix grammar and punctuation, remove filler words, "
        "preserve meaning, output only corrected text."
    )


@dataclass(slots=True)
class OutputConfig:
    engine: str = "auto"
    fallback_clipboard: bool = True
    typing_burst_chars: int = 24
    typing_burst_delay_ms: int = 8


@dataclass(slots=True)
class RuntimeConfig:
    metrics: bool = True
    log_level: str = "info"


@dataclass(slots=True)
class AppConfig:
    mode: str = "realtime_assist"
    input: InputConfig = field(default_factory=InputConfig)
    stt: SttConfig = field(default_factory=SttConfig)
    realtime: RealtimeConfig = field(default_factory=RealtimeConfig)
    llm: LlmConfig = field(default_factory=LlmConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> AppConfig:
        input_raw = raw.get("input", {})
        hotkey_raw = input_raw.get("hotkey", {})
        audio_raw = input_raw.get("audio", {})
        stt_raw = raw.get("stt", {})
        realtime_raw = raw.get("realtime", {})
        llm_raw = raw.get("llm", {})
        output_raw = raw.get("output", {})
        runtime_raw = raw.get("runtime", {})

        return cls(
            mode=raw.get("mode", "realtime_assist"),
            input=InputConfig(
                engine=input_raw.get("engine", "evdev"),
                hotkey=HotkeyConfig(
                    enabled=hotkey_raw.get("enabled", True),
                    key=hotkey_raw.get("key", "KEY_CAPSLOCK"),
                    behavior=hotkey_raw.get("behavior", "press_to_pause"),
                ),
                audio=AudioConfig(
                    backend=audio_raw.get("backend", "sounddevice"),
                    device=audio_raw.get("device", "default"),
                    sample_rate=audio_raw.get("sample_rate", 16000),
                    channels=audio_raw.get("channels", 1),
                    chunk_ms=audio_raw.get("chunk_ms", 30),
                    preroll_ms=audio_raw.get("preroll_ms", 250),
                ),
            ),
            stt=SttConfig(
                engine=stt_raw.get("engine", "faster_whisper"),
                model=stt_raw.get("model", "small.en"),
                partial_model=stt_raw.get("partial_model"),
                final_model=stt_raw.get("final_model"),
                device=stt_raw.get("device", "cuda"),
                compute_type=stt_raw.get("compute_type", "float16"),
                language=stt_raw.get("language", "en"),
                vad_filter=stt_raw.get("vad_filter", False),
                partial_interval_ms=stt_raw.get("partial_interval_ms", 400),
                min_partial_audio_ms=stt_raw.get("min_partial_audio_ms", 700),
                partial_window_s=stt_raw.get("partial_window_s", 8.0),
                no_speech_threshold=stt_raw.get("no_speech_threshold", 0.6),
                log_prob_threshold=stt_raw.get("log_prob_threshold", -1.0),
                compression_ratio_threshold=stt_raw.get("compression_ratio_threshold", 2.4),
                beam_size_final=stt_raw.get("beam_size_final", 4),
                beam_size_partial=stt_raw.get("beam_size_partial", 1),
            ),
            realtime=RealtimeConfig(
                commit_policy=realtime_raw.get("commit_policy", "stability_gated"),
                stability_threshold=realtime_raw.get("stability_threshold", 0.86),
                min_commit_chars=realtime_raw.get("min_commit_chars", 6),
                max_live_tail_chars=realtime_raw.get("max_live_tail_chars", 32),
                max_backspaces_per_patch=realtime_raw.get("max_backspaces_per_patch", 24),
                finalize_on_silence_ms=realtime_raw.get("finalize_on_silence_ms", 700),
                sentence_boundary_finalize=realtime_raw.get("sentence_boundary_finalize", True),
                patch_interval_ms=realtime_raw.get("patch_interval_ms", 350),
                freeze_on_focus_change=realtime_raw.get("freeze_on_focus_change", True),
                silence_rms_threshold=realtime_raw.get("silence_rms_threshold", 0.008),
                speech_ratio_threshold=realtime_raw.get("speech_ratio_threshold", 2.2),
                noise_floor_alpha=realtime_raw.get("noise_floor_alpha", 0.03),
                speech_hangover_ms=realtime_raw.get("speech_hangover_ms", 350),
                accuracy_refresh_ms=realtime_raw.get("accuracy_refresh_ms", 0),
                accuracy_min_audio_ms=realtime_raw.get("accuracy_min_audio_ms", 2500),
                stop_drain_ms=realtime_raw.get("stop_drain_ms", 320),
            ),
            llm=LlmConfig(
                engine=llm_raw.get("engine", "ollama"),
                model=llm_raw.get("model", "phi3:mini"),
                mode=llm_raw.get("mode", "pause_only"),
                timeout_ms=llm_raw.get("timeout_ms", 1600),
                prompt=llm_raw.get("prompt", LlmConfig().prompt),
            ),
            output=OutputConfig(
                engine=output_raw.get("engine", "auto"),
                fallback_clipboard=output_raw.get("fallback_clipboard", True),
                typing_burst_chars=output_raw.get("typing_burst_chars", 24),
                typing_burst_delay_ms=output_raw.get("typing_burst_delay_ms", 8),
            ),
            runtime=RuntimeConfig(
                metrics=runtime_raw.get("metrics", True),
                log_level=runtime_raw.get("log_level", "info"),
            ),
        )
