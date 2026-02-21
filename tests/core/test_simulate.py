from __future__ import annotations

from pathlib import Path

import pytest
from murmur.core.simulate import load_simulation_frames


def test_load_simulation_frames_yaml(tmp_path: Path) -> None:
    path = tmp_path / "frames.yaml"
    path.write_text(
        "partial:\n  - hello\n  - hello world\nfinal_text: hello world.\n",
        encoding="utf-8",
    )

    loaded = load_simulation_frames(str(path))

    assert loaded.partial == ["hello", "hello world"]
    assert loaded.final_text == "hello world."


def test_load_simulation_frames_requires_mapping(tmp_path: Path) -> None:
    path = tmp_path / "frames.yaml"
    path.write_text("- one\n- two\n", encoding="utf-8")

    with pytest.raises(TypeError):
        load_simulation_frames(str(path))


def test_load_simulation_frames_requires_string_partials(tmp_path: Path) -> None:
    path = tmp_path / "frames.yaml"
    path.write_text("partial: [hello, 123]\n", encoding="utf-8")

    with pytest.raises(TypeError):
        load_simulation_frames(str(path))
