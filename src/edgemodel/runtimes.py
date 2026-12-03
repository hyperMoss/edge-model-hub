import os
import platform
import shutil
import subprocess
from pathlib import Path

from .models import HardwareInfo, RuntimeInfo

RUNTIME_FLAGS = {
    "whisper-cli": "--version",
    "whisper-server": "--help",
    "llama-cli": "--version",
    "llama-server": "--version",
    "llama-embedding": "--version",
    "ffmpeg": "-version",
    "ffprobe": "-version",
    "em": "--version",
    "whisper": "--help",
    "ollama": "--version",
    "sherpa-onnx-offline": "--help",
    "sherpa-onnx-vad": "--help",
    "sherpa-onnx-offline-speaker-diarization": "--help",
}


def find_binary(name, home=None):
    directories = [str((home or Path.home()) / ".local/bin"), "/opt/homebrew/bin"]
    return shutil.which(name) or shutil.which(name, path=os.pathsep.join(directories))


def probe_runtimes(home=None):
    runtimes = []
    for name, flag in RUNTIME_FLAGS.items():
        binary = find_binary(name, home)
        version = None
        if binary and flag != "--help":
            try:
                result = subprocess.run([binary, flag], capture_output=True, text=True, timeout=1)
                if result.returncode == 0:
                    lines = (result.stdout + result.stderr).strip().splitlines()
                    if name == "whisper-cli":
                        version = next((line for line in lines if line.startswith("whisper.cpp version:")), None)
                    elif lines:
                        version = lines[0]
            except (OSError, subprocess.TimeoutExpired, UnicodeError):
                pass
        runtimes.append(RuntimeInfo(name, binary, version))
    return runtimes


def probe_hardware():
    machine = platform.machine()
    darwin = platform.system() == "Darwin"
    cpu = platform.processor() or machine
    memory = None
    if darwin:
        try:
            result = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string", "hw.memsize"], text=True, timeout=1
            )
            cpu, bytes_text = result.strip().rsplit("\n", 1)
            memory = int(bytes_text)
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
    else:
        try:
            memory = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        except (OSError, ValueError):
            pass
    disk = shutil.disk_usage("/")
    return HardwareInfo(machine, cpu, memory, disk.free, disk.total, darwin and machine == "arm64")
