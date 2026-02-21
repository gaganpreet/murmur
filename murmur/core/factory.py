from __future__ import annotations

from murmur.config.schema import AppConfig
from murmur.plugins.audio.base import AudioPlugin
from murmur.plugins.audio.sounddevice_audio import SounddeviceAudio
from murmur.plugins.input.base import InputPlugin
from murmur.plugins.input.evdev_input import EvdevInput


def build_input(config: AppConfig) -> InputPlugin:
    if config.input.engine == "evdev":
        return EvdevInput(config.input)
    raise ValueError(f"Unsupported input engine: {config.input.engine}")


def build_audio(config: AppConfig) -> AudioPlugin:
    if config.input.audio.backend == "sounddevice":
        return SounddeviceAudio(config.input.audio)
    raise ValueError(f"Unsupported audio backend: {config.input.audio.backend}")
