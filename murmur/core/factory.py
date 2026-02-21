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
from murmur.plugins.output.resilient_output import ResilientOutput
from murmur.plugins.output.stdout_output import StdoutOutput
from murmur.plugins.output.wtype_output import WtypeOutput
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
    if config.output.engine == "wtype":
        primary: OutputPlugin = (
            WtypeOutput() if shutil.which("wtype") is not None else StdoutOutput()
        )

        if config.output.fallback_clipboard and shutil.which("wl-copy") is not None:
            return ResilientOutput(primary=primary, fallback=ClipboardOutput())
        return primary

    if config.output.engine == "stdout":
        return StdoutOutput()
    raise ValueError(f"Unsupported output engine: {config.output.engine}")


def build_llm(config: AppConfig) -> LlmPlugin:
    if config.llm.engine == "passthrough":
        return PassthroughLlm()
    if config.llm.engine == "ollama":
        return OllamaLlm(model=config.llm.model)
    raise ValueError(f"Unsupported LLM engine: {config.llm.engine}")
