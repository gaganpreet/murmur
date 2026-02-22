# Murmur

Realtime-first, Wayland-native voice keyboard for Linux.

Murmur captures microphone audio, transcribes speech locally with Faster-Whisper, optionally cleans text with an LLM, and types output into the active app using a fallback output chain.

## Features

- Realtime dictation pipeline
- Profile-based config (`fast`, `balanced`, `accurate`)
- Wayland output fallback chain:
  - `wtype -> eitype -> dotool -> ydotool -> wl-copy`
- Setup wizard: `murmur setup`
- Diagnostics:
  - `murmur doctor`
  - `murmur output-backends`
  - `murmur output-probe`
- Replay and file transcription tooling for testing

## Quickstart

### 1) Install dependencies

- Python 3.11+
- `uv`
- At least one output tool (`wtype`, `dotool`, `ydotool`, or `wl-copy`)
- Optional: `ollama` for LLM cleanup

### 2) Install project deps

```bash
uv sync
```

### 3) Generate config

```bash
uv run murmur setup --output ~/.config/murmur/config.yaml
```

### 4) Check environment

```bash
uv run murmur doctor
uv run murmur output-backends --config ~/.config/murmur/config.yaml
uv run murmur output-probe --config ~/.config/murmur/config.yaml --text "murmur probe"
```

### 5) Run

```bash
uv run murmur run --config ~/.config/murmur/config.yaml
```

## Profiles

- `fast`: lowest latency, lower accuracy
- `balanced` (default): recommended daily mode
- `accurate`: slower, better final text quality

## Config (minimal)

```yaml
profile: balanced

input:
  hotkey:
    enabled: true
    key: KEY_SCROLLLOCK
    behavior: press_to_pause

output:
  engine: auto
  fallback_clipboard: true

notifications:
  enabled: true
  on_ready: true
  on_error: true
```

## KDE/Wayland Notes

If `wtype` is unsupported by compositor, Murmur falls back automatically (for example to `dotool`). Use `murmur output-probe` to verify active backend.

## Development

```bash
uv run ruff check .
uv run pytest -q
python -m compileall murmur tests
```

## Status

Murmur is currently in active development. Core dictation flow is working; UX and accuracy tuning are ongoing.
