from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from faster_whisper import WhisperModel
from murmur.config.schema import SttConfig


@dataclass
class FasterWhisperStream:
    config: SttConfig
    _partial_model: WhisperModel = field(init=False)
    _final_model: WhisperModel | None = field(default=None, init=False)
    _buffer: list[np.ndarray] = field(default_factory=list, init=False)
    _last_partial_at: float = field(default=0.0, init=False)
    _last_partial_text: str = field(default="", init=False)
    _last_refine_at: float = field(default=0.0, init=False)
    _last_refine_text: str = field(default="", init=False)

    def __post_init__(self) -> None:
        self._partial_model = self._build_model(self._partial_model_name())

        final_model_name = self._final_model_name()
        if final_model_name == self._partial_model_name():
            self._final_model = self._partial_model

    def warmup(self) -> None:
        silence = np.zeros(16000, dtype=np.float32)
        self._decode(
            silence,
            beam_size=self.config.beam_size_partial,
            model=self._partial_model,
        )

    def ingest(self, chunk: np.ndarray) -> str | None:
        if chunk.size == 0:
            return None

        self._buffer.append(chunk.astype(np.float32, copy=False))
        now = time.monotonic()
        interval_s = self.config.partial_interval_ms / 1000.0
        if now - self._last_partial_at < interval_s:
            return None
        self._last_partial_at = now

        audio = self._audio_buffer()
        min_samples = int((self.config.min_partial_audio_ms / 1000.0) * 16000)
        if audio.size < min_samples:
            return None

        window_samples = int(self.config.partial_window_s * 16000)
        partial_audio = audio[-window_samples:] if window_samples > 0 else audio

        text = self._decode(
            partial_audio,
            beam_size=self.config.beam_size_partial,
            model=self._partial_model,
        )
        if text == self._last_partial_text:
            return None
        self._last_partial_text = text
        return text

    def finalize(self) -> str:
        audio = self._audio_buffer()
        if audio.size == 0:
            return ""
        return self._decode_final(
            audio,
            beam_size=self.config.beam_size_final,
        )

    def refine(self, now_monotonic: float, interval_ms: int, min_audio_ms: int) -> str | None:
        if interval_ms <= 0:
            return None

        interval_s = interval_ms / 1000.0
        if now_monotonic - self._last_refine_at < interval_s:
            return None

        audio = self._audio_buffer()
        min_samples = int((min_audio_ms / 1000.0) * 16000)
        if audio.size < min_samples:
            return None

        self._last_refine_at = now_monotonic
        text = self._decode_final(
            audio,
            beam_size=self.config.beam_size_final,
        )
        if not text or text == self._last_refine_text:
            return None

        self._last_refine_text = text
        return text

    def transcribe_file(self, audio_file: str) -> str:
        source = Path(audio_file)
        if not source.exists():
            raise FileNotFoundError(f"Audio file not found: {source}")

        segments, _ = self._get_final_model().transcribe(str(source), **self._final_options())
        return " ".join(seg.text.strip() for seg in segments if seg.text).strip()

    def reset(self) -> None:
        self._buffer.clear()
        self._last_partial_at = 0.0
        self._last_partial_text = ""
        self._last_refine_at = 0.0
        self._last_refine_text = ""

    def _audio_buffer(self) -> np.ndarray:
        if not self._buffer:
            return np.array([], dtype=np.float32)
        return np.concatenate(self._buffer)

    def _decode(self, audio: np.ndarray, beam_size: int, model: WhisperModel) -> str:
        segments, _ = model.transcribe(audio, **self._partial_options(beam_size))
        return " ".join(seg.text.strip() for seg in segments if seg.text).strip()

    def _decode_final(self, audio: np.ndarray, beam_size: int) -> str:
        segments, _ = self._get_final_model().transcribe(audio, **self._final_options(beam_size))
        return " ".join(seg.text.strip() for seg in segments if seg.text).strip()

    def _partial_options(self, beam_size: int) -> dict[str, object]:
        return {
            "beam_size": beam_size,
            "language": self.config.language,
            "vad_filter": self.config.vad_filter,
            "condition_on_previous_text": False,
            "temperature": 0.0,
            "without_timestamps": True,
            "no_speech_threshold": self.config.no_speech_threshold,
            "log_prob_threshold": self.config.log_prob_threshold,
            "compression_ratio_threshold": self.config.compression_ratio_threshold,
        }

    def _final_options(self, beam_size: int | None = None) -> dict[str, object]:
        no_speech = min(self.config.no_speech_threshold, 0.35)
        options = {
            "beam_size": self.config.beam_size_final,
            "language": self.config.language,
            "vad_filter": False,
            "condition_on_previous_text": False,
            "temperature": 0.0,
            "without_timestamps": True,
            "no_speech_threshold": no_speech,
            "log_prob_threshold": -2.0,
            "compression_ratio_threshold": self.config.compression_ratio_threshold,
        }
        if beam_size is not None:
            options["beam_size"] = beam_size
        return options

    def _partial_model_name(self) -> str:
        return self.config.partial_model or self.config.model

    def _final_model_name(self) -> str:
        return self.config.final_model or self.config.model

    def _get_final_model(self) -> WhisperModel:
        if self._final_model is None:
            self._final_model = self._build_model(self._final_model_name())
        return self._final_model

    def _build_model(self, model_name: str) -> WhisperModel:
        return WhisperModel(
            model_size_or_path=model_name,
            device=self.config.device,
            compute_type=self.config.compute_type,
        )
