# edge-model-hub (`em`)

**English** | [简体中文](README.zh-CN.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![Zero Runtime Dependencies](https://img.shields.io/badge/dependencies-stdlib%20only-brightgreen.svg)](pyproject.toml)

A lightweight, zero-dependency CLI (`em`) that discovers local edge AI model weights across common caches, adopts them via symlinks without copying bytes, resolves named capability profiles for downstream scripts, and safely reclaims stale or duplicate cache files.

---

## Why `em`?

Local tools like `whisper.cpp`, `llama.cpp`, Hugging Face Hub, OpenAI Whisper, Ollama, and desktop audio apps each store multi-hundred-megabyte weights in different directories. Without a shared registry:

- Multiple tools download duplicate copies of the same Whisper/GGUF weights.
- Scripts hardcode fragile cache paths (or worse, `/tmp` files that vanish on reboot).
- Cleaning up interrupted downloads or temporary files risks deleting working models or active downloads.

`edge-model-hub` solves this with **pure Python 3.11+ standard library** and **zero background daemons**:

- **Zero-Copy Symlink Adoption**: Ready, persistent weights are linked into `~/.local/share/edgemodel/links/`—never duplicated.
- **Capability Profile Resolution**: Callers ask for `em resolve asr.interview --json` instead of hardcoding file paths.
- **Format & Integrity Validation**: Validates GGML (`lmgg`/`ggml`), GGUF (`GGUF`), PyTorch (`PK\x03\x04` / pickle), and ONNX (protobuf wire framing) headers before marking any asset `ready`.
- **Guarded Garbage Collection**: Separates safe cleanup (stale interrupted downloads and verified ephemeral duplicates) from advisory cleanup, checks scan-time file/inode identity via `dir_fd`, and prevents removing the last usable model in a variant.
- **Built-in Local Whisper Runner**: Run `em asr <audio>` offline via `ffmpeg` + `whisper-cli` with optional GGML Silero VAD (strictly rejecting incompatible `.onnx` VAD files).

---

## Discovered Caches & Supported Formats

`em scan` inspects standard local caches read-only and deduplicates identical storage blobs by device/inode (`st_dev, st_ino`) and resolved path:

| Source / Directory | Expected Models | Format Validation | Notes |
|---|---|---|---|
| `~/.cache/huggingface/hub/models--*/snapshots/*` | Whisper GGML, GGUF, ONNX | Header / Protobuf | Deduplicates HF snapshot symlinks to shared blobs |
| `~/.cache/huggingface/hub/tmp/*` | Interrupted downloads (`>10 MB`) | Magic bytes or `.part`/`.incomplete` | Only flagged `orphan` if inactive (`>= 1 hour` old) |
| `~/.cache/whisper/*.pt` | OpenAI Whisper PyTorch weights | ZIP / Pickle header | Marked `advisory_redundant` when stronger Whisper models exist |
| `~/Library/Caches/interview-transcriber/*` | Whisper GGML weights | GGML header | Adopted without copying |
| `~/Library/Caches/screenpipe/{vad,models}/*` | Silero VAD / Pyannote / WeSpeaker ONNX | Protobuf wire check | Classified under `vad` or `diarization` (`onnxruntime`) |
| `~/Library/Caches/llama.cpp/*` | Llama GGUF weights & embeddings | `GGUF` magic | Routed to `llm.local` or `embedding.local` |
| `~/.ollama/models/blobs/*` | Ollama blobs | `GGUF` magic / size | Identified as `ollama` runtime |
| `/private/tmp/{ggml-*.bin,*.gguf}` | Temporary weights | GGML / GGUF | Tagged `ephemeral`; `ephemeral_duplicate` if persistent copy exists |
| `~/.local/share/edgemodel/models/` | Curated downloads via `em pull` | Format + optional SHA-256 | Managed local downloads |

Detected local runtimes (`em doctor`): `whisper-cli`, `whisper-server`, `llama-cli`, `llama-server`, `llama-embedding`, `ffmpeg`, `ffprobe`, `em`, `whisper`, `ollama`, and `sherpa-onnx-*` binaries, alongside CPU, memory, disk free space, and Apple Silicon Metal availability.

---

## Installation

Requires **Python 3.11+** and [`uv`](https://docs.astral.sh/uv/) (or `pip`).

### Install via `uv` (recommended)

```sh
# Install directly from GitHub
uv tool install git+https://github.com/hyperMoss/edge-model-hub

# Or install from a local clone
git clone https://github.com/hyperMoss/edge-model-hub.git
cd edge-model-hub
uv tool install .
```

### Runtime dependencies for audio transcription (`em asr`)

`em` orchestrates existing native binaries on your `PATH`. On macOS:

```sh
brew install ffmpeg whisper-cpp
```

---

## Quick Start

```sh
# 1. Inspect hardware & installed local runtimes
em doctor

# 2. Scan existing model caches and create zero-copy links
em scan

# 3. View inventoried assets
em list

# 4. Resolve the interview ASR profile as JSON
em resolve asr.interview --json

# 5. Run local offline transcription (writes .txt, .srt, .json)
em asr recording.m4a --language zh --output-dir transcripts
```

If no compatible Whisper model exists on disk yet, pull one from the curated catalog or register an existing local file:

```sh
em pull --list
em pull whisper-large-v3-turbo-q8_0
em pull silero-vad-ggml          # Optional GGML Silero VAD for whisper-cli
em register ~/weights/ggml-small.bin
```

---

## Command Reference

| Command | Description | JSON Support |
|---|---|---|
| `em scan` | Scan local caches, verify file headers, refresh `registry.json` & managed symlinks | `--json` |
| `em list [--task <task>]` | List inventoried models (filterable by `asr`, `vad`, `diarization`, `llm`, `embedding`) | `--json` |
| `em doctor` | Inspect CPU, memory, free disk space, Metal support, and local binaries | `--json` |
| `em register <file...>` | Register custom model weights in place without copying | `--json` |
| `em resolve <profile>` | Resolve executable, model symlink, real blob path, compatible VAD, and defaults | `--json` |
| `em profile list` | List all configured capability profiles | `--json` |
| `em profile show <name>` | Inspect a single profile specification | `--json` |
| `em profile set <name> ...` | Customize `--task`, `--engine`, `--format`, `--preferred`, `--vad-profile`, `--defaults` | `--json` |
| `em pull --list \| <alias>` | List curated models or atomically download one into `~/.local/share/edgemodel/models/` | `--json` |
| `em gc [--dry-run \| --apply]` | Preview or execute safe / advisory cache cleanup | `--json` |
| `em asr <audio> [options]` | Convert audio to 16 kHz mono WAV via `ffmpeg` and transcribe with `whisper-cli` | — |

### `em asr` options

```text
em asr <audio> [--profile asr.interview] [--output-dir transcripts]
               [--language zh] [--prompt "..."] [--start 00:01:00] [--duration 30]
               [--threads 8] [--cpu] [--vad | --no-vad] [--force] [--keep-wav]
```

> **Note on Phase 1 scope**: `em asr` executes `whisper-cli` (`whisper.cpp`) and requires a compatible Whisper profile. `asr.fast` can resolve SenseVoice when both its model and runner (`sherpa-onnx-offline`) are installed, while the `sensevoice-small-onnx` catalog entry downloads only the INT8 ONNX weight file.

---

## Built-in Profiles & Script Integration

Built-in capability profiles:

- `asr.interview`: `whisper.cpp` (`ggml`), prefers `whisper-large-v3-turbo-q8_0` → `whisper-large-v3-turbo-q5_0` → any ready compatible Whisper model; optionally attaches `vad.whisper` (strictly GGML format; `.onnx` VADs are never passed to `whisper-cli`); defaults `{language: "zh", beam_size: 5, best_of: 5, chunk_seconds: 180, overlap_seconds: 5}`.
- `asr.fast`: Prefers `sensevoice-small*` (if runner is present) or `whisper.cpp` with fast decoding defaults `{language: "zh", beam_size: 1, best_of: 1}`.
- `vad.whisper`: GGML Silero VAD for `whisper.cpp`.
- `vad.onnx`: ONNX Silero VAD (`onnxruntime`).
- `diarization.default`: `onnxruntime` speaker segmentation / embedding models.
- `llm.local` & `embedding.local`: GGUF models for `llama.cpp`.

### Example: `em resolve asr.interview --json`

```json
{
  "profile": "asr.interview",
  "task": "asr",
  "engine": "whisper.cpp",
  "binary": "/opt/homebrew/bin/whisper-cli",
  "model_id": "whisper-large-v3-turbo-q8_0",
  "model_path": "/Users/you/.local/share/edgemodel/links/whisper-large-v3-turbo-q8_0.bin",
  "real_model_path": "/Users/you/.cache/huggingface/hub/models--ggerganov--whisper.cpp/blobs/...",
  "vad_model_path": null,
  "ephemeral": false,
  "defaults": {
    "language": "zh",
    "beam_size": 5,
    "best_of": 5,
    "chunk_seconds": 180,
    "overlap_seconds": 5
  }
}
```

Downstream scripts (Python, Node.js, shell) can invoke `em resolve <profile> --json` with a fallback to static paths so they stay decoupled from cache locations.

---

## Safe Garbage Collection

`em gc` separates deletions into two tiers and defaults to dry-run preview:

1. **Safe (`safe`)**:
   - Verified inactive interrupted downloads in `~/.cache/huggingface/hub/tmp/` (`>= 1 hour` old, regular files with known model magic or `.part`/`.incomplete` suffix).
   - Ephemeral files under `/private/tmp` only when a verified, header-valid persistent replacement with a distinct inode exists on disk.
2. **Advisory (`advisory`)**:
   - Persistent lower-rank models (e.g., `~/.cache/whisper/small.pt`) when a stronger model for the same task is available. **Never deleted automatically.**

```sh
# Preview reclaimable space (both commands do the same dry-run)
em gc
em gc --dry-run --json

# Delete only safe candidates
em gc --apply

# Also delete advisory candidates (preserves at least 1 valid model per task/engine/language variant)
em gc --apply --include-advisory

# Explicitly target one eligible candidate by ID
em gc --apply --id <asset-id>
```

Before unlinking any file, `em gc --apply` verifies the scan-time device/inode/size/mtime via `dir_fd` (`O_DIRECTORY` + `follow_symlinks=False`), refuses to unlink symlinks during automatic safe GC, and reports accurate `reclaimable_bytes` (`0` when additional hardlinks remain).

---

## Configuration & Storage

| Path / Env Var | Purpose | Default |
|---|---|---|
| `EDGEMODEL_CONFIG_DIR` | Stores `registry.json`, `profiles.json`, and lockfile | `~/.config/edgemodel` |
| `EDGEMODEL_DATA_DIR` | Stores managed `links/` and downloaded `models/` | `~/.local/share/edgemodel` |
| `EDGEMODEL_HOME` | Overrides home directory base for cache discovery | `~` |
| `EDGEMODEL_SCAN_ROOTS` | JSON array or `PATH`-separated list replacing default cache roots | Unset (scan standard caches) |
| `EDGEMODEL_PROFILE` | Default profile for `em asr` when `--profile` is omitted | `asr.interview` |

---

## Development

```sh
git clone https://github.com/hyperMoss/edge-model-hub.git
cd edge-model-hub
uv run pytest
```

## License

Released under the [MIT License](LICENSE).
