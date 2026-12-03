import io
import json
import subprocess
from pathlib import Path

import pytest

from edgemodel import asr, cli, registry
from edgemodel.catalog import CATALOG
from edgemodel.pull import pull_model


def test_cli_json_contract(sandbox, write_file, monkeypatch, capsys, tmp_path):
    model = write_file(tmp_path / "outside/ggml-small.bin")
    monkeypatch.setattr(registry, "find_binary", lambda name, home: f"/mock/{name}")
    for command, check in (
        (["register", str(model)], lambda data: data[0]["source_app"] == "registered"),
        (["scan"], lambda data: data[0]["id"] == "whisper-small-fp16"),
        (["list", "--task", "asr"], lambda data: data[0]["size_bytes"] == model.stat().st_size),
        (["doctor"], lambda data: data["hardware"]["disk_total_bytes"] > 0 and bool(data["runtimes"])),
        (["resolve", "asr.interview"], lambda data: data["model_path"].startswith(str(sandbox.links_dir))),
        (["profile", "list"], lambda data: "vad.whisper" in data),
        (["profile", "show", "vad.onnx"], lambda data: data["format"] == "onnx"),
        (["gc"], lambda data: data == {"safe": [], "advisory": [], "applied": False, "deleted": [], "errors": []}),
        (["pull", "--list"], lambda data: {item["alias"] for item in data} == set(CATALOG)),
    ):
        assert cli.main([*command, "--json"]) == 0
        output = capsys.readouterr()
        assert not output.err
        assert check(json.loads(output.out))


@pytest.mark.parametrize(("name", "message"), [
    ("bad-profile", "Unknown profile"),
    ("asr.interview", "No matching ready model"),
])
def test_resolve_errors_have_no_json_stdout(sandbox, capsys, name, message):
    assert cli.main(["resolve", name, "--json"]) == 1
    output = capsys.readouterr()
    assert not output.out
    assert message in output.err


@pytest.mark.parametrize(("vad_format", "option", "expect_vad"), [
    ("onnx", [], False), ("ggml", [], True), ("ggml", ["--no-vad"], False),
])
def test_asr_assembles_commands_and_cleans_temporary_wav(
    sandbox, write_file, monkeypatch, tmp_path, vad_format, option, expect_vad
):
    audio = write_file(tmp_path / "audio.m4a", b"synthetic")
    write_file(sandbox.models_dir / "ggml-large-v3-turbo-q8_0.bin")
    write_file(sandbox.models_dir / ("silero_vad_v5.onnx" if vad_format == "onnx" else "ggml-silero-v6.2.0.bin"))
    registry.refresh_registry(sandbox)
    monkeypatch.setattr(registry, "find_binary", lambda name, home: f"/mock/{name}")
    monkeypatch.setattr(asr, "find_binary", lambda name, home: f"/mock/{name}")
    output = tmp_path / "out"
    args = cli.build_parser().parse_args([
        "asr", str(audio), "--output-dir", str(output), "--start", "00:00:01", "--duration", "4",
        "--language", "en", "--prompt", "hello", "--threads", "2", "--cpu", *option,
    ])
    commands = []

    def run(command, *, check):
        assert check
        commands.append(command)
        if command[0] == "/mock/ffmpeg":
            write_file(Path(command[-1]), b"wav")
        else:
            assert Path(command[command.index("-f") + 1]).is_file()
            base = command[command.index("-of") + 1]
            for suffix in ("txt", "srt", "json"):
                write_file(Path(f"{base}.{suffix}"), b"output")

    outputs = asr.transcribe(args, sandbox, runner=run)
    ffmpeg, whisper = commands
    assert ffmpeg[5:-1] == [
        "-ss", "00:00:01", "-i", str(audio), "-t", "4.0", "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le"
    ]
    assert "-ng" in whisper and whisper[whisper.index("-l") + 1] == "en"
    assert whisper[whisper.index("--prompt") + 1] == "hello"
    assert whisper[whisper.index("-t") + 1] == "2"
    assert ("--vad" in whisper) == ("--vad-model" in whisper) == expect_vad
    if expect_vad:
        assert Path(whisper[whisper.index("--vad-model") + 1]).name == "silero-vad-ggml.bin"
    assert set(output.iterdir()) == set(outputs)
    assert not Path(ffmpeg[-1]).exists()

    with pytest.raises(ValueError, match="Output already exists"):
        asr.transcribe(args, sandbox, runner=run)
    args.force = args.keep_wav = True
    retained = asr.transcribe(args, sandbox, runner=run)
    assert (output / "audio.16k-mono.wav") in retained


def test_asr_subprocess_failure_preserves_previous_outputs(sandbox, write_file, monkeypatch, tmp_path):
    audio = write_file(tmp_path / "clip.wav")
    output = tmp_path / "out"
    old = write_file(output / "clip.transcript.txt", b"previous")
    write_file(sandbox.models_dir / "ggml-small.bin")
    monkeypatch.setattr(registry, "find_binary", lambda name, home: f"/mock/{name}")
    monkeypatch.setattr(asr, "find_binary", lambda name, home: f"/mock/{name}")
    args = cli.build_parser().parse_args(["asr", str(audio), "--output-dir", str(output), "--force"])

    def fail(command, *, check):
        raise subprocess.CalledProcessError(1, command)

    with pytest.raises(subprocess.CalledProcessError):
        asr.transcribe(args, sandbox, runner=fail)
    assert list(output.iterdir()) == [old]
    assert old.read_bytes() == b"previous"


@pytest.mark.parametrize("success", [True, False])
def test_pull_download_is_atomic_and_injectable(sandbox, success):
    model_data = b"lmgg-silero"
    alias = "silero-vad-ggml"
    model = CATALOG[alias]
    expected_path = sandbox.models_dir / model.filename
    sandbox.models_dir.mkdir(parents=True)
    expected_path.with_name(model.filename + ".part").write_bytes(b"leftover from interrupted pull")

    def open_fake(url, *, timeout):
        assert url == model.url
        assert not expected_path.exists()
        assert expected_path.with_name(model.filename + ".part").exists()
        response = io.BytesIO(model_data)
        response.headers = {"Content-Length": str(len(model_data) + int(not success))}
        return response

    if success:
        assert pull_model(alias, sandbox, opener=open_fake) == expected_path
        assert expected_path.read_bytes() == model_data
        assert pull_model(alias, sandbox, opener=open_fake) == expected_path
    else:
        with pytest.raises(ValueError, match="Incomplete download"):
            pull_model(alias, sandbox, opener=open_fake)
        assert not expected_path.exists()
    assert not list(sandbox.models_dir.glob("*.part"))
