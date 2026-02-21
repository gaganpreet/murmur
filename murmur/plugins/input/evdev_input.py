from __future__ import annotations

import select
import threading
from dataclasses import dataclass

from evdev import InputDevice, ecodes, list_devices
from murmur.config.schema import InputConfig


@dataclass
class EvdevInput:
    config: InputConfig

    def __post_init__(self) -> None:
        self._paused = True
        self._running = False
        self._thread: threading.Thread | None = None
        self._device: InputDevice | None = None
        self._lock = threading.Lock()
        self._hotkey_code = getattr(ecodes, self.config.hotkey.key, None)

    def _pick_device(self) -> InputDevice:
        candidates: list[InputDevice] = []
        for path in list_devices():
            device = InputDevice(path)
            try:
                caps = device.capabilities()
            except OSError:
                continue
            keys = caps.get(ecodes.EV_KEY, [])
            if not keys:
                continue
            if self._hotkey_code is None or self._hotkey_code in keys:
                candidates.append(device)

        if not candidates:
            raise RuntimeError("No evdev keyboard device found for configured hotkey")

        return candidates[0]

    def _loop(self) -> None:
        assert self._device is not None
        fd = self._device.fd
        while self._running:
            ready, _, _ = select.select([fd], [], [], 0.2)
            if not ready:
                continue
            for event in self._device.read():
                if event.type != ecodes.EV_KEY:
                    continue
                if self._hotkey_code is None:
                    continue
                if event.code != self._hotkey_code:
                    continue
                if event.value != 1:
                    continue
                with self._lock:
                    if self.config.hotkey.behavior == "press_to_pause":
                        self._paused = not self._paused

    def start(self) -> None:
        if not self.config.hotkey.enabled:
            with self._lock:
                self._paused = False
            return
        self._device = self._pick_device()
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        if self._device is not None:
            self._device.close()
            self._device = None

    def is_paused(self) -> bool:
        with self._lock:
            return self._paused

    def set_paused(self, value: bool) -> None:
        with self._lock:
            self._paused = value
