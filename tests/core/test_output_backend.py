from __future__ import annotations

from murmur.core.factory import output_backend_id
from murmur.plugins.output.multi_fallback_output import MultiFallbackOutput
from murmur.plugins.output.stdout_output import StdoutOutput


class _DummyOutput:
    def emit(self, text: str) -> None:
        del text

    def backspace(self, count: int) -> None:
        del count


def test_output_backend_id_for_stdout() -> None:
    output = StdoutOutput()

    assert output_backend_id(output) == "stdout"


def test_output_backend_id_for_multifallback_uses_active_backend() -> None:
    fallback = MultiFallbackOutput(
        outputs=[("dotool", _DummyOutput()), ("wl-copy", _DummyOutput())]
    )

    assert output_backend_id(fallback) == "dotool"
