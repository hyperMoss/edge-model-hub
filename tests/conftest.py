from pathlib import Path

import pytest

from edgemodel.paths import Paths


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    monkeypatch.setenv("EDGEMODEL_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("EDGEMODEL_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("EDGEMODEL_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("EDGEMODEL_SCAN_ROOTS", "[]")
    return Paths.from_env()


@pytest.fixture
def write_file():
    def write(path: Path, data=None):
        path.parent.mkdir(parents=True, exist_ok=True)
        if data is None:
            data = {
                ".pt": b"PK\x03\x04fixture",
                ".onnx": b"\x08\x08\x12\x06silero",
                ".gguf": b"GGUFfixture",
            }.get(path.suffix, b"lmgg-model")
        path.write_bytes(data)
        return path

    return write
