from __future__ import annotations

import time
from dataclasses import dataclass

from murmur.config.schema import AppConfig
from murmur.core.factory import build_audio, build_input
from murmur.plugins.llm.passthrough import PassthroughLlm
from murmur.plugins.output.stdout_output import StdoutOutput


@dataclass(slots=True)
class RuntimeComponents:
    llm: PassthroughLlm
    output: StdoutOutput


class Orchestrator:
    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self._input = build_input(config)
        self._audio = build_audio(config)
        self._components = RuntimeComponents(
            llm=PassthroughLlm(),
            output=StdoutOutput(),
        )

    def run(self) -> None:
        mode = self._config.mode
        print(f"murmur started in mode={mode}")
        print("press hotkey to unpause capture; Ctrl+C to stop")

        self._input.start()
        self._audio.start()
        started_at = time.monotonic()
        chunk_count = 0
        active_seconds = 0
        last_report = time.monotonic()
        try:
            while True:
                now = time.monotonic()
                paused = self._input.is_paused()
                chunk = self._audio.read_chunk(timeout_s=0.2)
                if chunk is None:
                    continue
                if paused:
                    continue

                chunk_count += 1
                active_seconds = int(now - started_at)

                if now - last_report >= 1.0:
                    print(
                        f"capturing: chunks={chunk_count} elapsed={active_seconds}s "
                        f"avg_abs={float(abs(chunk).mean()):.4f}"
                    )
                    last_report = now
        except KeyboardInterrupt:
            print("stopping murmur")
        finally:
            self._audio.stop()
            self._input.stop()
