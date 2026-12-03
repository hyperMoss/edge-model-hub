# edge-model-hub (`em`)

[English](README.md) | **简体中文**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![Zero Runtime Dependencies](https://img.shields.io/badge/dependencies-stdlib%20only-brightgreen.svg)](pyproject.toml)

一个轻量、零运行时依赖的本地命令行工具（`em`），用于自动盘点本机各处的端侧 AI 模型权重，通过零拷贝软链接统一纳管，按「能力 Profile」供下游工具动态解析调用，并在多重安全护栏保护下清理无效或重复缓存。

---

## 为什么需要 `em`？

本地跑 `whisper.cpp`、`llama.cpp`、Hugging Face Hub、OpenAI Whisper、Ollama 或各类桌面音频工具时，数百 MB 到数 GB 的模型权重往往散落在不同目录里。没有统一管理层时，常见痛点包括：

- 不同工具各自重复下载同一份 Whisper / GGUF 模型，快速挤占笔记本磁盘。
- 下游脚本硬编码缓存路径（甚至指向重启就会被清空的 `/tmp` 临时文件）。
- 手动清理中断下载或冗余缓存时，一不小心就会误删仍在使用的模型或正在下载的文件。

`edge-model-hub` 仅依赖 **Python 3.11+ 标准库**，**无需后台常驻守护进程**，提供：

- **零拷贝软链接纳管**：持久且校验通过的权重统一链接到 `~/.local/share/edgemodel/links/`，绝不复制文件占用额外空间。
- **能力 Profile 解耦**：调用方只需请求 `em resolve asr.interview --json`，无需关心模型实际存放位置。
- **格式与文件头校验**：在标记为 `ready` 前会验证 GGML（`lmgg`/`ggml`）、GGUF（`GGUF`）、PyTorch（`PK\x03\x04` / pickle）与 ONNX（protobuf 帧结构）文件头，防止损坏文件进入链路。
- **多重护栏缓存清理**：区分「安全自动清理（`safe`）」与「建议保留确认（`advisory`）」，仅对陈旧中断下载和已核验持久替代品的临时副本生效，删除前通过 `dir_fd` 校验扫描期设备/inode 身份，并在批量清理建议项时保证每种能力组合至少保留 1 个可用模型。
- **开箱即用的本地语音转写**：通过 `em asr <audio>` 调用本机 `ffmpeg` 与 `whisper-cli` 离线完成转写，支持自动挂载 GGML Silero VAD（严格拦截不兼容的 `.onnx` VAD 文件）。

---

## 自动发现的缓存与校验格式

`em scan` 以只读方式扫描常见端侧模型目录，并按设备号/inode（`st_dev, st_ino`）与真实路径自动去重：

| 来源 / 目录 | 识别模型类型 | 完整性校验 | 说明 |
|---|---|---|---|
| `~/.cache/huggingface/hub/models--*/snapshots/*` | Whisper GGML、GGUF、ONNX | 文件头 / Protobuf | 自动将 HF snapshot 软链折叠到同一份 blob |
| `~/.cache/huggingface/hub/tmp/*` | 中断下载残留（`>10 MB`） | 魔数或 `.part`/`.incomplete` | 仅当修改时间距今 `>= 1 小时` 才标为 `orphan` |
| `~/.cache/whisper/*.pt` | OpenAI Whisper PyTorch 权重 | ZIP / Pickle 文件头 | 存在更高规格同任务 Whisper 时标为 `advisory_redundant` |
| `~/Library/Caches/interview-transcriber/*` | Whisper GGML 权重 | GGML 文件头 | 零拷贝直接纳管 |
| `~/Library/Caches/screenpipe/{vad,models}/*` | Silero VAD / Pyannote / WeSpeaker ONNX | Protobuf 帧校验 | 归类为 `vad` 或 `diarization`（`onnxruntime`） |
| `~/Library/Caches/llama.cpp/*` | Llama GGUF 大模型与嵌入模型 | `GGUF` 魔数 | 自动路由到 `llm.local` 或 `embedding.local` |
| `~/.ollama/models/blobs/*` | Ollama 权重块 | `GGUF` 魔数 / 体积 | 标记为 `ollama` 运行时 |
| `/private/tmp/{ggml-*.bin,*.gguf}` | 临时权重文件 | GGML / GGUF | 标为 `ephemeral`；存在合法持久副本时标为 `ephemeral_duplicate` |
| `~/.local/share/edgemodel/models/` | 通过 `em pull` 下载的精选模型 | 格式校验 + 可选 SHA-256 | 由 `em` 统一管理的本地下载目录 |

`em doctor` 会自动探测本机硬件（CPU、内存、根目录剩余磁盘、Apple Silicon Metal 支持）以及常见本地推理可执行文件：`whisper-cli`、`whisper-server`、`llama-cli`、`llama-server`、`llama-embedding`、`ffmpeg`、`ffprobe`、`em`、`whisper`、`ollama` 及 `sherpa-onnx-*`。

---

## 安装指南

需要 **Python 3.11+** 与 [`uv`](https://docs.astral.sh/uv/)（或 `pip`）。

### 使用 `uv` 安装（推荐）

```sh
# 直接从 GitHub 安装
uv tool install git+https://github.com/hyperMoss/edge-model-hub

# 或克隆到本地后安装
git clone https://github.com/hyperMoss/edge-model-hub.git
cd edge-model-hub
uv tool install .
```

### 本地转写运行时依赖（`em asr`）

`em` 负责编排本机已有二进制工具。在 macOS 上可通过 Homebrew 安装：

```sh
brew install ffmpeg whisper-cpp
```

---

## 快速上手

```sh
# 1. 检查本机硬件与已安装的推理引擎
em doctor

# 2. 扫描本地模型缓存并建立零拷贝软链接
em scan

# 3. 查看已入库模型资产
em list

# 4. 以 JSON 解析默认面试/通用长音频转写 Profile
em resolve asr.interview --json

# 5. 运行本地离线转写（输出 .txt、.srt、.json）
em asr recording.m4a --language zh --output-dir transcripts
```

如果磁盘上还没有可用 Whisper 模型，可以直接从内置精选目录下载，或把已有权重文件原地注册进来：

```sh
em pull --list
em pull whisper-large-v3-turbo-q8_0
em pull silero-vad-ggml          # 可选：为 whisper-cli 下载兼容的 GGML Silero VAD
em register ~/weights/ggml-small.bin
```

---

## 命令参考

| 命令 | 说明 | JSON 输出 |
|---|---|---|
| `em scan` | 扫描本地缓存、校验文件头并刷新 `registry.json` 与受管软链 | `--json` |
| `em list [--task <task>]` | 列出已纳管模型（支持按 `asr` / `vad` / `diarization` / `llm` / `embedding` 过滤） | `--json` |
| `em doctor` | 检查 CPU、内存、剩余空间、Metal 加速及本地可用二进制 | `--json` |
| `em register <file...>` | 原地注册自定义路径的模型文件（不复制文件） | `--json` |
| `em resolve <profile>` | 解析对应能力的可执行文件、软链路径、真实路径、兼容 VAD 与默认参数 | `--json` |
| `em profile list` | 查看全部已配置的能力 Profile | `--json` |
| `em profile show <name>` | 查看单个 Profile 的详细规格 | `--json` |
| `em profile set <name> ...` | 自定义 `--task`、`--engine`、`--format`、`--preferred`、`--vad-profile`、`--defaults` | `--json` |
| `em pull --list \| <alias>` | 查看内置目录或原子下载模型至 `~/.local/share/edgemodel/models/` | `--json` |
| `em gc [--dry-run \| --apply]` | 预览或执行安全缓存清理 | `--json` |
| `em asr <audio> [options]` | 用 `ffmpeg` 转 16 kHz 单声道 WAV 并调用 `whisper-cli` 离线转写 | — |

### `em asr` 常用参数

```text
em asr <audio> [--profile asr.interview] [--output-dir transcripts]
               [--language zh] [--prompt "..."] [--start 00:01:00] [--duration 30]
               [--threads 8] [--cpu] [--vad | --no-vad] [--force] [--keep-wav]
```

> **Phase 1 边界说明**：当前 `em asr` 基于 `whisper-cli`（`whisper.cpp`）执行，因此要求所选 Profile 指向兼容的 Whisper 模型；`asr.fast` 在本机同时存在 SenseVoice 模型及其运行时（`sherpa-onnx-offline`）时会自动解析它，内置 `sensevoice-small-onnx` 目录项目前仅下载 INT8 ONNX 权重文件。

---

## 内置 Profile 与下游脚本集成

内置能力 Profile：

- `asr.interview`：使用 `whisper.cpp`（`ggml`），按优先级选择 `whisper-large-v3-turbo-q8_0` → `whisper-large-v3-turbo-q5_0` → 其它兼容 Whisper 模型；可选挂载 `vad.whisper`（严格校验 GGML 格式，绝不把 `.onnx` 传给 `whisper-cli`）；默认参数 `{language: "zh", beam_size: 5, best_of: 5, chunk_seconds: 180, overlap_seconds: 5}`。
- `asr.fast`：优先解析 `sensevoice-small*`（需有对应运行时），否则回退到快速解码配置的 `whisper.cpp`（`{language: "zh", beam_size: 1, best_of: 1}`）。
- `vad.whisper`：`whisper.cpp` 专用的 GGML Silero VAD。
- `vad.onnx`：`onnxruntime` 生态的 ONNX Silero VAD。
- `diarization.default`：`onnxruntime` 说话人分段与声纹嵌入模型。
- `llm.local` 与 `embedding.local`：`llama.cpp` 的 GGUF 模型与嵌入模型。

### `em resolve asr.interview --json` 输出示例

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

其他 Python / Node.js / Shell 脚本只需先尝试执行 `em resolve <profile> --json`，失败时优雅回退到原有静态查找路径，即可彻底摆脱硬编码路径。

---

## 安全垃圾回收（GC）机制

`em gc` 将清理候选分为两层，且默认只做预览（Dry-run）：

1. **安全可清理项（`safe`）**：
   - `~/.cache/huggingface/hub/tmp/` 下已停止下载的孤儿文件（普通文件、修改时间距今 `>= 1 小时`、具备已知模型魔数或 `.part`/`.incomplete` 后缀）。
   - `/private/tmp` 下的临时权重，**仅当**磁盘上存在同族、可读取且通过文件头校验的持久化替代文件（且非同一硬链 inode）时才纳入。
2. **建议确认项（`advisory`）**：
   - 当存在更高规格的同任务持久化模型时，较低规格的持久化模型（例如 `~/.cache/whisper/small.pt`）仅列为建议，**默认绝不删除**。

```sh
# 预览清理计划（两条命令等价）
em gc
em gc --dry-run --json

# 仅执行安全清理（删除 orphan 与已核验的临时副本）
em gc --apply

# 一并清理建议项（会自动为每个 task / engine / 语言变体至少保留 1 个有效可用模型）
em gc --apply --include-advisory

# 按资产 ID 精确清理某一个符合条件的文件
em gc --apply --id <asset-id>
```

在真正执行 `unlink` 前，`em gc --apply` 会通过 `dir_fd`（`O_DIRECTORY` + `follow_symlinks=False`）再次核验扫描期记录的 `dev / ino / size / mtime`，禁止在自动安全清理中误删软链接，并准确计算实际可释放字节数 `reclaimable_bytes`（存在额外硬链接时记为 `0`）。

---

## 配置与存储路径

| 路径 / 环境变量 | 用途 | 默认值 |
|---|---|---|
| `EDGEMODEL_CONFIG_DIR` | 存放 `registry.json`、`profiles.json` 与互斥锁文件 | `~/.config/edgemodel` |
| `EDGEMODEL_DATA_DIR` | 存放受管 `links/` 软链接与 `models/` 下载目录 | `~/.local/share/edgemodel` |
| `EDGEMODEL_HOME` | 覆盖扫描默认缓存时使用的主目录 | `~` |
| `EDGEMODEL_SCAN_ROOTS` | JSON 数组或路径分隔列表，用于覆盖默认扫描目录 | 未设置（扫描标准缓存） |
| `EDGEMODEL_PROFILE` | `em asr` 未传 `--profile` 时的默认 Profile | `asr.interview` |

---

## 本地开发与测试

```sh
git clone https://github.com/hyperMoss/edge-model-hub.git
cd edge-model-hub
uv run pytest
```

## 开源许可

本项目基于 [MIT License](LICENSE) 开源。
