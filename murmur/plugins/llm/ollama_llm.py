from __future__ import annotations

import re
from dataclasses import dataclass

import requests


@dataclass
class OllamaLlm:
    model: str
    host: str = "http://127.0.0.1:11434"

    def rewrite(self, text: str, prompt: str, timeout_ms: int) -> str:
        if not text.strip():
            return text

        payload = {
            "model": self.model,
            "stream": False,
            "system": prompt,
            "prompt": text,
            "options": {"temperature": 0},
        }
        timeout_s = max(timeout_ms / 1000.0, 0.1)

        try:
            response = requests.post(
                f"{self.host}/api/generate",
                json=payload,
                timeout=timeout_s,
            )
            response.raise_for_status()
            data = response.json()
            output = str(data.get("response", "")).strip()
        except requests.RequestException:
            return text
        else:
            cleaned = _sanitize_llm_output(output)
            return cleaned or text


_TAG_RE = re.compile(r"<[^>]+>")


def _sanitize_llm_output(output: str) -> str:
    candidate = output.strip()
    if not candidate:
        return ""

    lowered = candidate.lower()
    if "system-reminder" in lowered or "operational mode" in lowered:
        return ""

    candidate = _TAG_RE.sub("", candidate)
    lines = [line.strip() for line in candidate.splitlines()]
    filtered = [
        line
        for line in lines
        if line
        and not line.lower().startswith("assistant:")
        and not line.lower().startswith("system:")
    ]
    return " ".join(filtered).strip()
