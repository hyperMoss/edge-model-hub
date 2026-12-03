import math
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from .registry import resolve_profile
from .runtimes import find_binary
from .scanner import is_valid_model_file, readable_size


def transcribe(args, paths, *, runner=None):
    profile = resolve_profile(args.profile, paths)
    if profile.task != "asr" or profile.engine != "whisper.cpp":
        raise ValueError(f"em asr requires a whisper.cpp ASR profile: {args.profile}")

    ffmpeg = find_binary("ffmpeg", paths.home)
    if not ffmpeg:
        raise ValueError("ffmpeg is required for audio conversion")
    audio = Path(args.audio).expanduser().absolute()
    if not readable_size(audio):
        raise ValueError(f"Cannot read audio file: {audio}")
    if args.threads < 1:
        raise ValueError("--threads must be positive")
    if args.duration is not None and (args.duration <= 0 or not math.isfinite(args.duration)):
        raise ValueError("--duration must be a positive finite number")

    output_dir = Path(args.output_dir).expanduser().absolute()
    wav_name = f"{audio.stem}.16k-mono.wav"
    output_name = f"{audio.stem}.transcript"
    names = [f"{output_name}.{extension}" for extension in ("txt", "srt", "json")]
    if args.keep_wav:
        names.append(wav_name)
    outputs = [output_dir / name for name in names]
    if audio.resolve() in [destination.resolve() for destination in outputs]:
        raise ValueError("Audio input conflicts with an output path")
    if any(path.is_symlink() for path in outputs):
        raise ValueError("Transcription output must not be a symlink")
    if not args.force and any(os.path.lexists(path) for path in outputs):
        raise ValueError(f"Output already exists in {output_dir}. Use --force to overwrite.")
    output_dir.mkdir(parents=True, exist_ok=True)

    runner = runner or subprocess.run
    with TemporaryDirectory(prefix=".em-asr-", dir=output_dir) as directory:
        staging = Path(directory)
        wav = staging / wav_name
        ffmpeg_args = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y"]
        if args.start:
            ffmpeg_args.extend(["-ss", args.start])
        ffmpeg_args.extend(["-i", str(audio)])
        if args.duration is not None:
            ffmpeg_args.extend(["-t", str(args.duration)])
        ffmpeg_args.extend(["-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(wav)])
        runner(ffmpeg_args, check=True)

        defaults = profile.defaults
        whisper_args = [
            profile.binary, "-m", profile.model_path, "-f", str(wav),
            "-l", args.language or defaults.get("language", "zh"), "-t", str(args.threads),
            "-bs", str(defaults.get("beam_size", 5)), "-bo", str(defaults.get("best_of", 5)),
            "-otxt", "-osrt", "-oj", "-of", str(staging / output_name),
        ]
        if args.cpu:
            whisper_args.append("-ng")
        if args.prompt:
            whisper_args.extend(["--prompt", args.prompt])
        vad = profile.vad_model_path
        if args.vad and vad and Path(vad).resolve().suffix.lower() != ".onnx" and is_valid_model_file(vad, "ggml"):
            whisper_args.extend(["--vad", "--vad-model", vad])
        runner(whisper_args, check=True)

        if not all((staging / name).is_file() for name in names):
            raise ValueError("Transcription did not produce all expected outputs")
        published = []
        backups = {}
        for destination in outputs:
            if destination.is_symlink():
                raise ValueError(f"Output must not be a symlink: {destination}")
            if args.force and destination.exists():
                backup = staging / f".backup-{destination.name}"
                os.link(destination, backup)
                backups[destination] = backup
        try:
            for destination in outputs:
                source = staging / destination.name
                if destination in backups:
                    os.replace(source, destination)
                else:
                    os.link(source, destination)
                published.append(destination)
        except OSError:
            for destination in reversed(published):
                if destination in backups:
                    os.replace(backups[destination], destination)
                else:
                    destination.unlink()
            raise
    return outputs
