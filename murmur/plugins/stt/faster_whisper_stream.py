from __future__ import annotations

import time
from dataclasses import dataclass, field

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
        if audio.size < 4000:
            return None

        text = self._decode(audio, beam_size=self.config.beam_size_partial)
        if text == self._last_partial_text:
            return None
        self._last_partial_text = text
        return text

    def finalize(self) -> str:
        audio = self._audio_buffer()
        if audio.size == 0:
            return ""
        return self._decode(audio, beam_size=self.config.beam_size_final)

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
        )
        return " ".join(seg.text.strip() for seg in segments if seg.text).strip()
