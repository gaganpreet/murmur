from __future__ import annotations

import shutil
import subprocess

from murmur.config.schema import NotificationsConfig


class Notifier:
    def __init__(self, config: NotificationsConfig) -> None:
        self._config = config
        self._notify_send = shutil.which("notify-send")

    def recording_started(self) -> None:
        if self._config.enabled and self._config.on_start:
            self._emit("Murmur", "Recording started")

    def recording_stopped(self) -> None:
        if self._config.enabled and self._config.on_stop:
            self._emit("Murmur", "Recording stopped")

    def transcription_ready(self, text: str) -> None:
        if not (self._config.enabled and self._config.on_ready):
            return
        body = "Transcription ready"
        if self._config.show_text_preview:
            preview = text.strip()[: self._config.preview_chars]
            body = preview or body
        self._emit("Murmur", body)

    def error(self, message: str) -> None:
        if self._config.enabled and self._config.on_error:
            self._emit("Murmur error", message)

    def _emit(self, title: str, body: str) -> None:
        if self._notify_send is None:
            return
        subprocess.run([self._notify_send, title, body], check=False)
