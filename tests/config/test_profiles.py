from __future__ import annotations

from murmur.config.schema import AppConfig


def test_profile_defaults_to_balanced() -> None:
    config = AppConfig.from_dict({})

    assert config.profile == "balanced"
    assert config.stt.partial_model == "tiny.en"
    assert config.stt.final_model == "base.en"


def test_fast_profile_is_low_latency() -> None:
    config = AppConfig.from_dict({"profile": "fast"})

    assert config.stt.final_model == "tiny.en"
    assert config.realtime.patch_interval_ms == 180
    assert config.realtime.finalize_on_silence_ms == 900


def test_accurate_profile_prefers_small_final_model() -> None:
    config = AppConfig.from_dict({"profile": "accurate"})

    assert config.stt.final_model == "small.en"
    assert config.realtime.stability_threshold == 0.9
