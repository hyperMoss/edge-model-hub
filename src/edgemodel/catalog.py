from dataclasses import dataclass

HF = "https://huggingface.co"
SENSEVOICE = f"{HF}/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main"


@dataclass(frozen=True)
class CatalogModel:
    filename: str
    url: str
    task: str
    engine: str
    format: str
    notes: str
    sha256: str | None = None


CATALOG = {
    "silero-vad-ggml": CatalogModel(
        "ggml-silero-v6.2.0.bin", f"{HF}/ggml-org/whisper-vad/resolve/main/ggml-silero-v6.2.0.bin",
        "vad", "whisper.cpp", "ggml", "Silero VAD for whisper-cli.",
    ),
    "whisper-large-v3-turbo-q8_0": CatalogModel(
        "ggml-large-v3-turbo-q8_0.bin", f"{HF}/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q8_0.bin",
        "asr", "whisper.cpp", "ggml", "Multilingual Whisper Large v3 Turbo, 8-bit.",
    ),
    "whisper-large-v3-turbo-q5_0": CatalogModel(
        "ggml-large-v3-turbo-q5_0.bin", f"{HF}/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q5_0.bin",
        "asr", "whisper.cpp", "ggml", "Multilingual Whisper Large v3 Turbo, 5-bit.",
    ),
    "sensevoice-small-onnx": CatalogModel(
        "sensevoice-small.int8.onnx", f"{SENSEVOICE}/model.int8.onnx",
        "asr", "onnxruntime", "onnx", "INT8 weight only. A SenseVoice runner also needs its matching tokens.txt.",
    ),
}
