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
    _model: WhisperModel = field(init=False)
    _buffer: list[np.ndarray] = field(default_factory=list, init=False)
    _last_partial_at: float = field(default=0.0, init=False)
    _last_partial_text: str = field(default="", init=False)

    def __post_init__(self) -> None:
        self._model = WhisperModel(
            model_size_or_path=self.config.model,
            device=self.config.device,
            compute_type=self.config.compute_type,
        )

    def warmup(self) -> None:
        silence = np.zeros(16000, dtype=np.float32)
        self._decode(silence, beam_size=self.config.beam_size_partial)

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

        text = self._decode(partial_audio, beam_size=self.config.beam_size_partial)
        if text == self._last_partial_text:
            return None
        self._last_partial_text = text
        return text

    def finalize(self) -> str:
        audio = self._audio_buffer()
        if audio.size == 0:
            return ""
        return self._decode(audio, beam_size=self.config.beam_size_final)

    def transcribe_file(self, audio_file: str) -> str:
        source = Path(audio_file)
        if not source.exists():
            raise FileNotFoundError(f"Audio file not found: {source}")

        segments, _ = self._model.transcribe(
            str(source),
            beam_size=self.config.beam_size_final,
            language=self.config.language,
            vad_filter=self.config.vad_filter,
            condition_on_previous_text=False,
            temperature=0.0,
            without_timestamps=True,
            no_speech_threshold=self.config.no_speech_threshold,
            log_prob_threshold=self.config.log_prob_threshold,
            compression_ratio_threshold=self.config.compression_ratio_threshold,
        )
        return " ".join(seg.text.strip() for seg in segments if seg.text).strip()

    def reset(self) -> None:
        self._buffer.clear()
        self._last_partial_at = 0.0
        self._last_partial_text = ""

    def _audio_buffer(self) -> np.ndarray:
        if not self._buffer:
            return np.array([], dtype=np.float32)
        return np.concatenate(self._buffer)

    def _decode(self, audio: np.ndarray, beam_size: int) -> str:
        segments, _ = self._model.transcribe(
            audio,
            beam_size=beam_size,
            language=self.config.language,
            vad_filter=self.config.vad_filter,
            condition_on_previous_text=False,
            temperature=0.0,
            without_timestamps=True,
            no_speech_threshold=self.config.no_speech_threshold,
            log_prob_threshold=self.config.log_prob_threshold,
            compression_ratio_threshold=self.config.compression_ratio_threshold,
        )
        return " ".join(seg.text.strip() for seg in segments if seg.text).strip()
