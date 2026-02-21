from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SpeechGate:
    base_threshold: float
    ratio_threshold: float
    noise_floor_alpha: float
    hangover_ms: int

    def __post_init__(self) -> None:
        self._noise_floor = max(self.base_threshold * 0.5, 1e-5)
        self._last_speech_ms = 0
        self._started_ms = 0
        self._initialized = False

    def update(self, rms: float, now_ms: int) -> bool:
        if self._started_ms == 0:
            self._started_ms = now_ms

        if not self._initialized:
            self._noise_floor = max(rms, 1e-5)
            self._initialized = True

        threshold = max(self.base_threshold, self._noise_floor * self.ratio_threshold)
        if rms >= threshold:
            self._last_speech_ms = now_ms
            return True

        if self._last_speech_ms and (now_ms - self._last_speech_ms) <= self.hangover_ms:
            return True

        alpha = min(max(self.noise_floor_alpha, 0.0), 1.0)
        self._noise_floor = ((1.0 - alpha) * self._noise_floor) + (alpha * max(rms, 1e-6))
        return False

    def silence_ms(self, now_ms: int) -> int:
        if self._last_speech_ms == 0:
            if self._started_ms == 0:
                return 0
            return max(0, now_ms - self._started_ms)
        return max(0, now_ms - self._last_speech_ms)

    @property
    def noise_floor(self) -> float:
        return self._noise_floor
