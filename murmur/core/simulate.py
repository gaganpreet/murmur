from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(slots=True)
class SimulationFrames:
    partial: list[str]
    final_text: str | None


def load_simulation_frames(path: str) -> SimulationFrames:
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Simulation file not found: {source}")

    with source.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}

    if not isinstance(payload, dict):
        raise TypeError("Simulation file must contain a top-level mapping")

    partial = payload.get("partial", [])
    if not isinstance(partial, list) or not all(isinstance(x, str) for x in partial):
        raise TypeError("Simulation 'partial' must be a list of strings")

    final_text = payload.get("final_text")
    if final_text is not None and not isinstance(final_text, str):
        raise TypeError("Simulation 'final_text' must be a string or null")

    return SimulationFrames(partial=partial, final_text=final_text)
