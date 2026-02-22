from __future__ import annotations

import shutil

from murmur.config.schema import AppConfig
from murmur.plugins.audio.base import AudioPlugin
from murmur.plugins.audio.sounddevice_audio import SounddeviceAudio
from murmur.plugins.input.base import InputPlugin
from murmur.plugins.input.evdev_input import EvdevInput
from murmur.plugins.llm.base import LlmPlugin
from murmur.plugins.llm.ollama_llm import OllamaLlm
from murmur.plugins.llm.passthrough import PassthroughLlm
from murmur.plugins.output.base import OutputPlugin
from murmur.plugins.output.clipboard_output import ClipboardOutput
from murmur.plugins.output.dotool_output import DotoolOutput
from murmur.plugins.output.eitype_output import EitypeOutput
from murmur.plugins.output.multi_fallback_output import MultiFallbackOutput
from murmur.plugins.output.stdout_output import StdoutOutput
from murmur.plugins.output.wtype_output import WtypeOutput
from murmur.plugins.output.ydotool_output import YdotoolOutput
from murmur.plugins.stt.base import SttPlugin
from murmur.plugins.stt.faster_whisper_stream import FasterWhisperStream


def build_input(config: AppConfig) -> InputPlugin:
    if config.input.engine == "evdev":
        return EvdevInput(config.input)
    raise ValueError(f"Unsupported input engine: {config.input.engine}")


def build_audio(config: AppConfig) -> AudioPlugin:
    if config.input.audio.backend == "sounddevice":
        return SounddeviceAudio(config.input.audio)
    raise ValueError(f"Unsupported audio backend: {config.input.audio.backend}")


def build_stt(config: AppConfig) -> SttPlugin:
    if config.stt.engine == "faster_whisper":
        return FasterWhisperStream(config.stt)
    raise ValueError(f"Unsupported STT engine: {config.stt.engine}")


def build_output(config: AppConfig) -> OutputPlugin:
    if config.output.engine in {"wtype", "auto"}:
        backends: list[tuple[str, OutputPlugin]] = []
        if shutil.which("wtype") is not None:
            backends.append(("wtype", WtypeOutput()))
        if shutil.which("eitype") is not None:
            backends.append(("eitype", EitypeOutput()))
        if shutil.which("dotool") is not None:
            backends.append(("dotool", DotoolOutput()))
        if shutil.which("ydotool") is not None:
            backends.append(("ydotool", YdotoolOutput()))

        if config.output.fallback_clipboard and shutil.which("wl-copy") is not None:
            backends.append(("wl-copy", ClipboardOutput()))

        if not backends:
            return StdoutOutput()
        if len(backends) == 1:
            return backends[0][1]
        return MultiFallbackOutput(outputs=backends)

    if config.output.engine == "stdout":
        return StdoutOutput()
    raise ValueError(f"Unsupported output engine: {config.output.engine}")


def resolve_output_backend_order(config: AppConfig) -> list[str]:
    if config.output.engine == "stdout":
        return ["stdout"]

    if config.output.engine in {"wtype", "auto"}:
        order: list[str] = []
        if shutil.which("wtype") is not None:
            order.append("wtype")
        if shutil.which("eitype") is not None:
            order.append("eitype")
        if shutil.which("dotool") is not None:
            order.append("dotool")
        if shutil.which("ydotool") is not None:
            order.append("ydotool")
        if config.output.fallback_clipboard and shutil.which("wl-copy") is not None:
            order.append("wl-copy")
        return order or ["stdout"]

    return [f"unsupported:{config.output.engine}"]


def output_backend_id(output: OutputPlugin) -> str:
    if isinstance(output, MultiFallbackOutput):
        return output.active_backend_name or output.preferred_backend_name or "unknown"
    if isinstance(output, WtypeOutput):
        return "wtype"
    if isinstance(output, EitypeOutput):
        return "eitype"
    if isinstance(output, DotoolOutput):
        return "dotool"
    if isinstance(output, YdotoolOutput):
        return "ydotool"
    if isinstance(output, ClipboardOutput):
        return "wl-copy"
    if isinstance(output, StdoutOutput):
        return "stdout"
    return output.__class__.__name__.lower()


def build_llm(config: AppConfig) -> LlmPlugin:
    if config.llm.engine == "passthrough":
        return PassthroughLlm()
    if config.llm.engine == "ollama":
        return OllamaLlm(model=config.llm.model)
    raise ValueError(f"Unsupported LLM engine: {config.llm.engine}")
