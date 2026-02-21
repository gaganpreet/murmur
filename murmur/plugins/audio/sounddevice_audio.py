from __future__ import annotations

import contextlib
import queue
from dataclasses import dataclass

import numpy as np
import sounddevice as sd
from murmur.config.schema import AudioConfig


@dataclass
class SounddeviceAudio:
    config: AudioConfig

    def __post_init__(self) -> None:
        self._queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=64)
        self._stream: sd.InputStream | None = None

    def _callback(
        self,
        indata: np.ndarray,
        frames: int,
        time_info: object,
        status: sd.CallbackFlags,
    ) -> None:
        del frames
        del time_info
        if status:
            return
        chunk = np.copy(indata[:, 0])
        try:
            self._queue.put_nowait(chunk)
        except queue.Full:
            with contextlib.suppress(queue.Empty):
                self._queue.get_nowait()
            with contextlib.suppress(queue.Full):
                self._queue.put_nowait(chunk)

    def start(self) -> None:
        blocksize = int(self.config.sample_rate * (self.config.chunk_ms / 1000.0))
        stream = sd.InputStream(
            samplerate=self.config.sample_rate,
            channels=self.config.channels,
            dtype="float32",
            blocksize=blocksize,
            callback=self._callback,
            device=None if self.config.device == "default" else self.config.device,
        )
        stream.start()
        self._stream = stream

    def stop(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def read_chunk(self, timeout_s: float) -> np.ndarray | None:
        try:
            return self._queue.get(timeout=timeout_s)
        except queue.Empty:
            return None

    def list_devices(self) -> list[str]:
        devices = sd.query_devices()
        rows: list[str] = []
        for idx, device in enumerate(devices):
            if int(device.get("max_input_channels", 0)) < 1:
                continue
            name = str(device.get("name", f"device-{idx}"))
            sr = int(device.get("default_samplerate", self.config.sample_rate))
            rows.append(f"{idx}: {name} (input, default_sr={sr})")
        return rows
