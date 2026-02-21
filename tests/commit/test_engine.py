from __future__ import annotations

from typing import Any

from murmur.commit.engine import CommitEngine
from murmur.config.schema import RealtimeConfig


def _engine(**kwargs: Any) -> CommitEngine:
    config = RealtimeConfig(**kwargs)
    return CommitEngine(config)


def test_partial_commit_waits_for_word_boundary() -> None:
    engine = _engine(min_commit_chars=1, stability_threshold=0.0)

    patch = engine.update_partial("hello")

    assert patch.backspaces == 0
    assert patch.text == "hello"


def test_partial_commit_commits_prior_words() -> None:
    engine = _engine(min_commit_chars=1, stability_threshold=0.0)
    engine.update_partial("hello")

    patch = engine.update_partial("hello world")

    assert patch.backspaces == 0
    assert patch.text == " world"


def test_backspace_cap_prevents_large_rewrite() -> None:
    engine = _engine(
        min_commit_chars=1,
        stability_threshold=0.0,
        max_backspaces_per_patch=3,
    )
    engine.update_partial("hello world")

    patch = engine.update_partial("goodbye world")

    assert patch.backspaces == 0
    assert patch.text == ""


def test_flush_final_rewrites_tail() -> None:
    engine = _engine(min_commit_chars=1, stability_threshold=0.0)
    engine.update_partial("hello wrd")

    patch = engine.flush_final("hello world.")

    assert patch.backspaces == 2
    assert patch.text == "orld."
