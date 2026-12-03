import json

import pytest

from edgemodel.cli import main
from edgemodel.registry import refresh_registry, resolve_profile, write_json


@pytest.fixture
def whisper_lookup():
    return lambda binary: f"/mock/{binary}" if binary == "whisper-cli" else None


def test_zero_copy_and_stale_links(sandbox, write_file):
    model = write_file(sandbox.models_dir / "ggml-small.bin")
    sandbox.links_dir.mkdir(parents=True)
    stale = sandbox.links_dir / "stale.bin"
    stale.symlink_to(model)
    broken = sandbox.links_dir / "broken.bin"
    broken.symlink_to(model.with_suffix(".missing"))
    unrelated = write_file(sandbox.links_dir / "user-file")
    asset, = refresh_registry(sandbox)
    active = sandbox.links_dir / "whisper-small-fp16.bin"
    assert active.is_symlink() and active.samefile(model)
    assert str(active.readlink()) == asset.path
    assert stale.is_symlink() and broken.is_symlink()
    assert json.loads(sandbox.registry_path.read_text())["managed_links"] == [active.name]
    assert unrelated.is_file()
    assert json.loads(sandbox.registry_path.read_text())["schema_version"] == 1
    assert not list(sandbox.config_dir.glob(".registry.json.*"))
    model.unlink()
    assert refresh_registry(sandbox) == []
    assert not active.is_symlink()
    assert stale.is_symlink() and broken.is_symlink()


def test_atomic_write_keeps_previous_document_on_failure(tmp_path):
    target = tmp_path / "data.json"
    write_json(target, {"value": 1})
    with pytest.raises(TypeError):
        write_json(target, {"value": object()})
    assert json.loads(target.read_text()) == {"value": 1}
    assert list(tmp_path.iterdir()) == [target]


def test_interview_profile_resolution_and_vad_compatibility(sandbox, write_file, whisper_lookup):
    model = write_file(sandbox.models_dir / "ggml-large-v3-turbo-q8_0.bin")
    write_file(sandbox.models_dir / "ggml-large-v3-turbo-q5_0.bin")
    write_file(sandbox.models_dir / "silero_vad_v5.onnx")
    refresh_registry(sandbox)
    result = resolve_profile("asr.interview", sandbox, binary_lookup=whisper_lookup)
    assert result.model_id == "whisper-large-v3-turbo-q8_0"
    assert result.real_model_path == str(model)
    assert result.model_path == str(sandbox.links_dir / f"{result.model_id}.bin")
    assert result.vad_model_path is None
    assert result.defaults == {
        "language": "zh", "beam_size": 5, "best_of": 5, "chunk_seconds": 180, "overlap_seconds": 5,
    }

    write_file(sandbox.models_dir / "ggml-silero-v6.2.0.bin", b"onnx disguised as a bin")
    refresh_registry(sandbox)
    assert resolve_profile("asr.interview", sandbox, binary_lookup=whisper_lookup).vad_model_path is None
    write_file(sandbox.models_dir / "ggml-silero-v6.2.0.bin")
    refresh_registry(sandbox)
    assert resolve_profile("asr.interview", sandbox, binary_lookup=whisper_lookup).vad_model_path == str(
        sandbox.links_dir / "silero-vad-ggml.bin"
    )
    assert main(["profile", "set", "asr.interview", "--vad-profile", "vad.onnx"]) == 0
    assert resolve_profile("asr.interview", sandbox, binary_lookup=whisper_lookup).vad_model_path is None


def test_missing_binary_and_ephemeral_model_fallback(sandbox, write_file, whisper_lookup):
    from edgemodel.scanner import scan_models

    temp = sandbox.home / "temp"
    model = write_file(temp / "ggml-large-v3-turbo-q5_0.bin")
    assets = scan_models(sandbox, tmp_dir=temp)
    result = resolve_profile("asr.interview", sandbox, assets=assets, binary_lookup=whisper_lookup)
    assert result.ephemeral
    assert result.model_path == str(model)
    with pytest.raises(ValueError, match="No runtime binary.*whisper-cli"):
        resolve_profile("asr.interview", sandbox, assets=assets, binary_lookup=lambda _: None)


def test_fast_profile_prefers_sensevoice_and_falls_back_to_whisper(sandbox, write_file, whisper_lookup):
    write_file(sandbox.models_dir / "ggml-large-v3-turbo-q8_0.bin")
    write_file(sandbox.models_dir / "sensevoice-small.int8.onnx")
    assert resolve_profile("asr.fast", sandbox, binary_lookup=lambda name: f"/mock/{name}").engine == "onnxruntime"
    fallback = resolve_profile("asr.fast", sandbox, binary_lookup=whisper_lookup)
    assert fallback.model_id == "whisper-large-v3-turbo-q8_0"
    assert fallback.defaults["beam_size"] == 1


def test_profile_set_partial_defaults_and_custom_profile(sandbox, capsys):
    assert main(["profile", "set", "asr.interview", "--defaults", '{"language":"en"}', "--json"]) == 0
    updated = json.loads(capsys.readouterr().out)
    assert updated["defaults"]["language"] == "en"
    assert updated["defaults"]["beam_size"] == 5
    assert main(["profile", "set", "custom", "--task", "asr", "--preferred", "whisper-*"]) == 0
    capsys.readouterr()
    assert main(["profile", "show", "custom", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["preferred"] == ["whisper-*"]
    assert main(["profile", "set", "vad.whisper", "--format", "onnx"]) == 1
    assert "requires format=ggml" in capsys.readouterr().err


def test_managed_link_update_uses_atomic_swap(sandbox, write_file, monkeypatch):
    import os
    from pathlib import Path

    from edgemodel import registry

    original = write_file(sandbox.models_dir / "first/ggml-small.bin")
    refresh_registry(sandbox)
    link = sandbox.links_dir / "whisper-small-fp16.bin"
    next_target = sandbox.models_dir / "second/ggml-small.bin"
    next_target.parent.mkdir()
    original.rename(next_target)
    original_replace = os.replace
    swaps = []

    def observe(source, target):
        if target == link:
            assert link.is_symlink() and link.readlink() == original
            assert Path(source).is_symlink()
            swaps.append((source, target))
        original_replace(source, target)

    monkeypatch.setattr(registry.os, "replace", observe)
    refresh_registry(sandbox)
    assert len(swaps) == 1 and link.readlink() == next_target


def test_refresh_preserves_user_replacement_of_previously_managed_name(sandbox, write_file):
    model = write_file(sandbox.models_dir / "ggml-small.bin")
    refresh_registry(sandbox)
    link = sandbox.links_dir / "whisper-small-fp16.bin"
    user_target = model.with_name("user-target")
    link.unlink()
    link.symlink_to(user_target)
    refresh_registry(sandbox)
    assert link.is_symlink() and link.readlink() == user_target
    assert json.loads(sandbox.registry_path.read_text())["managed_links"] == []
    model.unlink()
    refresh_registry(sandbox)
    assert link.is_symlink() and link.readlink() == user_target
