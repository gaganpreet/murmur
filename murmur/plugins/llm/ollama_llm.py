from __future__ import annotations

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
            return output or text
