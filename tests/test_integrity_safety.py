import hashlib
import io
import os
from dataclasses import replace
from pathlib import Path

import pytest

from edgemodel import asr, cli, gc, registry
from edgemodel.catalog import CATALOG
from edgemodel.pull import list_catalog, pull_model
from edgemodel.scanner import ORPHAN_MIN_SIZE, classify, is_valid_model_file, scan_models


@pytest.mark.parametrize(("fmt", "data", "valid"), [
    ("ggml", b"ggml", True), ("ggml", b"GGUF", False),
    ("gguf", b"GGUF", True), ("gguf", b"lmgg", False),
    ("pt", b"\x80\x05fixture", True), ("pt", b"\x80\x01fixture", False),
    ("onnx", b"\x08\x08\x12\x06silero", True),
    ("onnx", b"\x08\x08\x12\x07pytorch", True),
    ("onnx", b"\x08\x07\x12\x07pytorch", True),
    ("onnx", b" \n<html>error</html>", False),
    ("onnx", b"\x08\x1f\x12\x06silero", False),
    ("onnx", b"\x08\x08\x12\x06sil", False),
    ("onnx", b"\x08\x08\x12\x06silero\x80", False),
    ("onnx", b"\x08\x08\x12\x06silero\x3a\x88\x27" + b"x" * 5000, True),
])
def test_format_headers(write_file, tmp_path, fmt, data, valid):
    extension = {"ggml": "bin"}.get(fmt, fmt)
    path = write_file(tmp_path / f"ggml-small.{extension}", data)
    assert is_valid_model_file(path, fmt) is valid
    assert classify(path).status == ("ready" if valid else "corrupt")


def large_file(write_file, path, data, mtime=1):
    write_file(path, data)
    with path.open("r+b") as stream:
        stream.truncate(ORPHAN_MIN_SIZE + 1)
    os.utime(path, (mtime, mtime))
    return path


def test_orphan_requires_verified_parent_age_type_and_evidence(sandbox, write_file, tmp_path):
    hub_tmp = sandbox.home / ".cache/huggingface/hub/tmp"
    old = large_file(write_file, hub_tmp / "old.part", b"data")
    large_file(write_file, hub_tmp / "active.incomplete", b"GGUF", mtime=7199)
    large_file(write_file, hub_tmp / "unrelated", b"data")
    large_file(write_file, hub_tmp / "nested/old", b"lmgg")
    fake = large_file(write_file, tmp_path / "fake/huggingface/hub/tmp/old", b"lmgg")
    (hub_tmp / "alias.incomplete").symlink_to(fake)
    assert {asset.path for asset in scan_models(
        sandbox, scan_roots=[hub_tmp, fake], now=7200,
    ) if asset.status == "orphan"} == {str(old)}
    assert not scan_models(sandbox, scan_roots=[old], now=5, orphan_min_age_seconds=5)


@pytest.mark.parametrize("swap", ["file", "parent-symlink", "parent-hardlink"])
def test_gc_rechecks_scan_identity_and_parent(sandbox, write_file, tmp_path, swap):
    path = large_file(write_file, sandbox.home / ".cache/huggingface/hub/tmp/old", b"lmgg")
    assets = scan_models(sandbox, scan_roots=[path], now=7200)
    plan = gc.build_gc_plan(assets)
    assert len(plan.safe) == 1
    if swap == "file":
        path.rename(path.with_name("original"))
        large_file(write_file, path, b"lmgg")
    else:
        other = path.parent.rename(tmp_path / "moved")
        if swap == "parent-symlink":
            path.parent.symlink_to(other)
        else:
            path.parent.mkdir()
            os.link(other / path.name, path)
    assert gc.apply_gc(assets, plan) == []
    assert path.is_file()


def test_hardlinks_and_partial_gc_errors(sandbox, write_file, monkeypatch):
    hub_tmp = sandbox.home / ".cache/huggingface/hub/tmp"
    first = large_file(write_file, hub_tmp / "a", b"lmgg")
    last = large_file(write_file, hub_tmp / "z", b"lmgg")
    alias = last.with_name("zz")
    os.link(last, alias)
    assets = scan_models(sandbox, scan_roots=[hub_tmp], now=7200)
    assert len(assets) == 2 and assets[1].aliases == [str(alias)]
    plan = gc.build_gc_plan(assets)
    assert [item.reclaimable_bytes for item in plan.safe] == [first.stat().st_size, 0]
    unlink = os.unlink

    def fail_late(name, **kwargs):
        if name == last.name and kwargs.get("dir_fd") is not None:
            raise PermissionError("injected unlink error")
        unlink(name, **kwargs)

    monkeypatch.setattr(gc.os, "unlink", fail_late)
    errors = []
    assert gc.apply_gc(assets, plan, errors=errors) == [assets[0].id]
    assert not first.exists() and last.exists() and alias.exists()
    assert errors == [{"id": assets[1].id, "path": str(last), "error": "injected unlink error"}]


def test_bulk_gc_keeps_one_english_variant(sandbox, write_file):
    paths = [write_file(sandbox.models_dir / f"ggml-{name}.bin")
             for name in ("tiny.en", "small.en", "large-v3-turbo")]
    assets = scan_models(sandbox)
    plan = gc.build_gc_plan(assets)
    assert len(plan.advisory) == 2
    assert len(gc.apply_gc(assets, plan, include_advisory=True)) == 1
    assert sum(path.exists() for path in paths[:2]) == 1


def test_corrupt_replacement_prevents_gc_and_enables_temporary_fallback(sandbox, write_file):
    temporary = write_file(sandbox.home / "tmp/ggml-large-v3-turbo-q5_0.bin")
    persistent = write_file(sandbox.models_dir / "ggml-large-v3-turbo-q8_0.bin")
    assets = scan_models(sandbox, tmp_dir=temporary.parent)
    plan = gc.build_gc_plan(assets)
    assert len(plan.safe) == 1
    persistent.write_bytes(b"html error")
    assert gc.apply_gc(assets, plan) == []
    resolved = registry.resolve_profile("asr.interview", sandbox, assets=assets, binary_lookup=lambda _: "/mock")
    assert resolved.ephemeral and resolved.real_model_path == str(temporary)
    primary, = registry.refresh_registry(sandbox)
    assert primary.status == "corrupt"
    assert not list(sandbox.links_dir.iterdir())


def test_hardlinked_replacement_is_not_distinct(sandbox, write_file):
    persistent = write_file(sandbox.models_dir / "ggml-large-v3-turbo-q8_0.bin")
    temporary = sandbox.home / "tmp/ggml-large-v3-turbo-q5_0.bin"
    temporary.parent.mkdir(parents=True)
    os.link(persistent, temporary)
    original = classify(persistent)
    duplicate = classify(temporary, ephemeral=True)
    assert not gc.persistent_replacement(duplicate, original)
    asset, = scan_models(sandbox, tmp_dir=temporary.parent)
    assert asset.path == str(persistent) and asset.aliases == [str(temporary)]


def test_catalog_download_checks_format_and_hash(sandbox, write_file, monkeypatch):
    data = b"\x08\x08\x12\x06silero"
    alias = next(alias for alias, item in CATALOG.items() if item.format == "onnx")
    model = replace(CATALOG[alias], sha256=hashlib.sha256(data).hexdigest())
    monkeypatch.setitem(CATALOG, alias, model)
    destination = write_file(sandbox.models_dir / model.filename, b"<html>error</html>")

    def present():
        return next(item["present"] for item in list_catalog(scan_models(sandbox)) if item["alias"] == alias)

    def opener(payload):
        def open_fake(*args, **kwargs):
            response = io.BytesIO(payload)
            response.headers = {"Content-Length": str(len(payload))}
            return response
        return open_fake

    assert not present()
    for invalid in (b"<html>again</html>", b"\x08\x07\x12\x06silero"):
        with pytest.raises(ValueError, match="Invalid ONNX"):
            pull_model(alias, sandbox, opener=opener(invalid))
        assert destination.read_bytes() == b"<html>error</html>"
    assert pull_model(alias, sandbox, opener=opener(data)) == destination
    assert present()


def test_asr_dangling_wav_and_rollback(sandbox, write_file, monkeypatch, tmp_path):
    audio = write_file(tmp_path / "clip.m4a")
    write_file(sandbox.models_dir / "ggml-small.bin")
    monkeypatch.setattr(registry, "find_binary", lambda name, home: name)
    monkeypatch.setattr(asr, "find_binary", lambda name, home: name)
    output = tmp_path / "out"
    old = [write_file(output / f"clip.transcript.{ext}", b"old") for ext in ("txt", "srt", "json")]
    wav = output / "clip.16k-mono.wav"
    wav.symlink_to(tmp_path / "missing")
    args = cli.build_parser().parse_args(["asr", str(audio), "--force", "--keep-wav", "--output-dir", str(output)])
    with pytest.raises(ValueError, match="symlink"):
        asr.transcribe(args, sandbox, runner=lambda *_a, **_kw: pytest.fail("Called subprocess"))
    assert wav.is_symlink() and not wav.exists()
    wav.unlink()

    def runner(command, *, check):
        if command[0] == "ffmpeg":
            write_file(Path(command[-1]), b"wav")
        else:
            base = command[command.index("-of") + 1]
            for ext in ("txt", "srt", "json"):
                write_file(Path(f"{base}.{ext}"), b"new")

    original_replace = os.replace

    def fail_mid_publish(source, target):
        if target == old[1]:
            raise PermissionError("injected publication error")
        original_replace(source, target)

    monkeypatch.setattr(asr.os, "replace", fail_mid_publish)
    with pytest.raises(PermissionError, match="injected"):
        asr.transcribe(args, sandbox, runner=runner)
    assert all(path.read_bytes() == b"old" for path in old)
    assert set(output.iterdir()) == set(old)
