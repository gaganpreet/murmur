from __future__ import annotations

import wave
from pathlib import Path

import numpy as np


def iter_wav_chunks(file_path: str, target_sample_rate: int, chunk_ms: int) -> list[np.ndarray]:
    source = Path(file_path)
    if not source.exists():
        raise FileNotFoundError(f"Audio file not found: {source}")

    with wave.open(str(source), "rb") as wav:
        channels = wav.getnchannels()
        sample_width = wav.getsampwidth()
        sample_rate = wav.getframerate()
        frame_count = wav.getnframes()
        raw = wav.readframes(frame_count)

    audio = _to_float32(raw, sample_width)
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)

    if sample_rate != target_sample_rate:
        audio = _resample_linear(audio, sample_rate, target_sample_rate)

    chunk_samples = max(1, int(target_sample_rate * (chunk_ms / 1000.0)))
    chunks: list[np.ndarray] = []
    for start in range(0, len(audio), chunk_samples):
        chunk = audio[start : start + chunk_samples]
        if chunk.size > 0:
            chunks.append(chunk.astype(np.float32, copy=False))
    return chunks


def _to_float32(raw: bytes, sample_width: int) -> np.ndarray:
    if sample_width == 1:
        data = np.frombuffer(raw, dtype=np.uint8).astype(np.float32)
        return (data - 128.0) / 128.0
    if sample_width == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
        return data / 32768.0
    if sample_width == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32)
        return data / 2147483648.0
    raise ValueError(f"Unsupported WAV sample width: {sample_width}")


def _resample_linear(audio: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    if audio.size == 0 or src_rate <= 0 or dst_rate <= 0:
        return audio.astype(np.float32, copy=False)

    duration_s = audio.size / float(src_rate)
    target_size = max(1, round(duration_s * dst_rate))

    src_x = np.linspace(0.0, duration_s, num=audio.size, endpoint=False)
    dst_x = np.linspace(0.0, duration_s, num=target_size, endpoint=False)
    out = np.interp(dst_x, src_x, audio)
    return out.astype(np.float32, copy=False)
