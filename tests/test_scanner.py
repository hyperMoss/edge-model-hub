import os
import json

import pytest

from edgemodel.paths import Paths
from edgemodel.scanner import ORPHAN_MIN_SIZE, scan_models


def test_hf_symlinks_deduplicate_and_report_blob_size(sandbox, write_file):
    repo = sandbox.home / ".cache/huggingface/hub/models--ggerganov--whisper.cpp"
    blob = write_file(repo / "blobs/abc", b"lmgg" * 170)
    snapshots = [
        repo / f"snapshots/{item}/ggml-large-v3-turbo-q8_0.bin" for item in ("a", "b")
    ]
    for snapshot in snapshots:
        snapshot.parent.mkdir(parents=True)
        snapshot.symlink_to("../../blobs/abc")

    asset, = scan_models(sandbox, home=sandbox.home, tmp_dir=sandbox.home / "tmp", scan_roots=[repo])
    assert asset.id == "whisper-large-v3-turbo-q8_0"
    assert asset.path == str(snapshots[0])
    assert asset.real_path == str(blob)
    assert asset.size_bytes == 680
    assert asset.source_app == "huggingface"
    assert asset.status == "ready"


def test_scan_default_locations_and_statuses(sandbox, write_file, monkeypatch):
    monkeypatch.delenv("EDGEMODEL_SCAN_ROOTS")
    home = sandbox.home
    temp = home / "temp"
    cache = home / "Library/Caches"
    orphan = write_file(home / ".cache/huggingface/hub/tmp/download", b"lmgg")
    with orphan.open("r+b") as stream:
        stream.truncate(ORPHAN_MIN_SIZE + 1)
    os.utime(orphan, (1, 1))
    write_file(orphan.with_name("small"), b"lmgg")
    small = write_file(home / ".cache/whisper/small.pt")
    persistent = write_file(cache / "interview-transcriber/ggml-large-v3-turbo-q8_0.bin")
    duplicate = write_file(temp / "ggml-large-v3-turbo-q5_0.bin")
    sole = write_file(temp / "ggml-tiny.en.bin")
    silero = write_file(cache / "screenpipe/vad/silero_vad_v5.onnx")
    segmentation = write_file(cache / "screenpipe/models/segmentation-3.0.onnx")
    wespeaker = write_file(cache / "screenpipe/models/wespeaker_en_voxceleb_CAM++.onnx")
    llama = write_file(cache / "llama.cpp/llama-3.2-1b-Q4_K_M.gguf")
    embedding = write_file(cache / "llama.cpp/bge-small-en-v1.5-f16.gguf")
    ollama = write_file(home / ".ollama/models/blobs/sha256-abc", b"GGUF\0")
    managed = write_file(sandbox.models_dir / "nested/sensevoice-small.int8.onnx")

    assets = {asset.path: asset for asset in scan_models(Paths.from_env(), tmp_dir=temp)}
    assert set(assets) == {str(path) for path in (
        orphan, small, persistent, duplicate, sole, silero, segmentation, wespeaker, llama, embedding, ollama, managed
    )}
    orphan_asset = assets[str(orphan)]
    assert (orphan_asset.status, orphan_asset.format, orphan_asset.ephemeral) == ("orphan", "ggml", False)
    assert "lmgg" in orphan_asset.notes
    assert assets[str(duplicate)].status == "ephemeral_duplicate"
    assert assets[str(sole)].status == "ready"
    assert assets[str(sole)].ephemeral
    assert (assets[str(small)].engine, assets[str(small)].format) == ("openai-whisper", "pt")
    assert assets[str(small)].advisory_redundant
    assert assets[str(small)].status == "ready"
    assert assets[str(persistent)].quality_rank > assets[str(duplicate)].quality_rank > assets[str(small)].quality_rank
    for file, task, family in (
        (silero, "vad", "silero-vad"), (segmentation, "diarization", "pyannote-segmentation"),
        (wespeaker, "diarization", "wespeaker-cam++"),
    ):
        asset = assets[str(file)]
        assert (asset.task, asset.format, asset.engine, asset.family, asset.source_app) == (
            task, "onnx", "onnxruntime", family, "screenpipe"
        )
    assert (assets[str(llama)].task, assets[str(llama)].quant) == ("llm", "q4_k_m")
    assert assets[str(embedding)].task == "embedding"
    assert assets[str(ollama)].engine == "ollama"
    assert assets[str(managed)].id == "sensevoice-small-onnx"


@pytest.mark.parametrize("encoding", ["json", "path"])
def test_custom_scan_roots_replace_defaults(sandbox, write_file, monkeypatch, tmp_path, encoding):
    root = tmp_path / "custom root"
    other_root = tmp_path / "other"
    model = write_file(root / "ggml-small.bin")
    other = write_file(other_root / "ggml-medium.bin")
    write_file(sandbox.home / "Library/Caches/interview-transcriber/ggml-base.bin")
    roots = [str(root), str(other_root)]
    monkeypatch.setenv("EDGEMODEL_SCAN_ROOTS", json.dumps(roots) if encoding == "json" else ":".join(roots))
    assert {asset.path for asset in scan_models()} == {str(model), str(other)}


def test_ephemeral_precision_and_runtime_are_checked(sandbox, write_file):
    temp = sandbox.home / "temp"
    low = write_file(sandbox.models_dir / "ggml-large-v3-turbo-q5_0.bin")
    high = write_file(temp / "ggml-large-v3-turbo-q8_0.bin")
    onnx = write_file(sandbox.models_dir / "silero_vad_v5.onnx")
    ggml = write_file(temp / "ggml-silero-v6.2.0.bin")
    assets = {asset.path: asset for asset in scan_models(sandbox, tmp_dir=temp)}
    assert all(assets[str(path)].status == "ready" for path in (low, high, onnx, ggml))
