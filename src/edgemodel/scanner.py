import hashlib
import os
import re
import stat
import time
from dataclasses import replace
from pathlib import Path

from .models import ModelAsset
from .paths import Paths

ORPHAN_MIN_AGE_SECONDS = 3600
ORPHAN_MIN_SIZE = 10_000_000
GGML_MAGIC = (b"lmgg", b"ggml")
QUANT = re.compile(r"(?<![a-z0-9])(iq\d(?:_[a-z0-9]+)*|q\d+(?:_[a-z0-9]+)*|f(?:p)?(?:16|32)|bf16)(?![a-z0-9])")
WHISPER = re.compile(r"(large-v3-turbo|large-v[123]|large|medium|small|base|tiny)(\.en)?(?=$|[-_.])")
WHISPER_RANK = {
    "tiny": 1, "base": 2, "small": 3, "medium": 4, "large": 5,
    "large-v1": 5, "large-v2": 6, "large-v3": 7, "large-v3-turbo": 8,
}


def magic_bytes(path):
    try:
        with Path(path).open("rb") as stream:
            return stream.read(4)
    except OSError:
        return b""


def inode_key(info):
    return info.st_dev, info.st_ino


def file_identity(info):
    return (*inode_key(info), info.st_mode, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _varint(data, offset):
    value = 0
    for shift in range(0, 70, 7):
        if offset >= len(data):
            raise EOFError
        byte = data[offset]
        offset += 1
        if shift == 63 and byte > 1:
            raise ValueError
        value |= (byte & 127) << shift
        if byte < 128:
            return value, offset
    raise ValueError


def _onnx_header(data, size):
    if not data or data[:1] in (b"<", b"{", b"[", b"#", b" ", b"\t", b"\r", b"\n"):
        return False
    offset = count = 0
    try:
        while offset < len(data):
            tag, offset = _varint(data, offset)
            field, wire = tag >> 3, tag & 7
            if not 1 <= field < 2**29:
                return False
            if wire == 0:
                value, offset = _varint(data, offset)
                if field == 1 and not 1 <= value <= 30:
                    return False
            elif wire == 2:
                length, offset = _varint(data, offset)
                offset += length
            elif wire in (1, 5):
                offset += 8 if wire == 1 else 4
            else:
                return False
            if offset > len(data):
                return offset <= size and count >= 2
            count += 1
    except EOFError:
        return size > len(data) and count >= 2
    except ValueError:
        return False
    return count >= 2


def is_valid_model_file(path, file_format):
    try:
        path = Path(path)
        info = path.stat()
        if not stat.S_ISREG(info.st_mode) or not info.st_size:
            return False
        with path.open("rb") as stream:
            data = stream.read(4096 if file_format == "onnx" else 4)
    except OSError:
        return False
    if file_format == "ggml":
        return data in GGML_MAGIC
    if file_format == "gguf":
        return data == b"GGUF"
    if file_format == "pt":
        return data == b"PK\x03\x04" or data[:2] in tuple(bytes((128, n)) for n in range(2, 6))
    if file_format == "onnx":
        return _onnx_header(data, info.st_size)
    return bool(data)


def readable_size(path):
    try:
        info = Path(path).stat()
        if stat.S_ISREG(info.st_mode) and info.st_size > 0 and os.access(path, os.R_OK):
            return info.st_size
    except OSError:
        pass
    return 0


def slug(text):
    return re.sub(r"[^a-z0-9_+.\-]+", "-", text.lower()).strip("-.") or "model"


def classify(path, source_hint=None, ephemeral=False, orphan=True, *, home=None,
             now=None, orphan_min_age_seconds=ORPHAN_MIN_AGE_SECONDS):
    path = Path(path).expanduser().absolute()
    try:
        info = path.lstat()
        target = path.stat()
        parent_identity = inode_key(path.parent.stat())
    except OSError:
        return None
    if not stat.S_ISREG(target.st_mode):
        return None
    size = target.st_size
    hub_tmp = (Path(home or Path.home()) / ".cache/huggingface/hub/tmp").resolve()
    in_hub_tmp = orphan and path.parent.resolve() == hub_tmp
    orphan = (
        in_hub_tmp and stat.S_ISREG(info.st_mode)
        and size > ORPHAN_MIN_SIZE
        and (time.time() if now is None else now) - info.st_mtime >= orphan_min_age_seconds
        and (path.name.endswith((".incomplete", ".part")) or magic_bytes(path) in (*GGML_MAGIC, b"GGUF"))
    )

    if in_hub_tmp and not orphan:
        return None

    name = path.stem.lower()
    context = str(path).lower()
    extension = path.suffix.lower()
    source = source_hint or "local"
    if source_hint is None:
        if "/huggingface/hub/" in context:
            source = "huggingface"
        elif "/screenpipe/" in context:
            source = "screenpipe"
        elif "/interview-transcriber/" in context:
            source = "interview-transcriber"
        elif "/llama.cpp/" in context:
            source = "llama.cpp"
        elif "/.ollama/models/" in context:
            source = "ollama"
        elif "/.cache/whisper/" in context:
            source = "openai-whisper"

    family = slug(name.removeprefix("ggml-"))
    task, engine, file_format = "unknown", "unknown", "unknown"
    quant_match = QUANT.search(name)
    quant = quant_match[0] if quant_match else "unknown"
    quant = {"f16": "fp16", "f32": "fp32"}.get(quant, quant)
    model_rank = 0
    magic = magic_bytes(path) if orphan or source == "ollama" else b""
    whisper = WHISPER.match(name.removeprefix("ggml-").removeprefix("whisper-"))

    if extension == ".pt" and (source == "openai-whisper" or whisper):
        task, engine, file_format, quant = "asr", "openai-whisper", "pt", "pt"
        if source == "local":
            source = "openai-whisper"
    elif extension == ".pt":
        file_format = quant = "pt"
    elif extension == ".bin" and name.startswith("ggml-"):
        file_format = "ggml"
        if "silero" in name:
            family, task, engine = "silero-vad", "vad", "whisper.cpp"
            quant = "fp32" if quant == "unknown" else quant
        elif whisper or "whisper" in context:
            task, engine = "asr", "whisper.cpp"
            quant = "fp16" if quant == "unknown" else quant
    elif extension == ".onnx":
        engine, file_format, quant = "onnxruntime", "onnx", "onnx"
        if "silero" in name and "vad" in name:
            family, task = "silero-vad", "vad"
        elif name == "segmentation-3.0":
            family, task = "pyannote-segmentation", "diarization"
        elif "wespeaker" in name:
            family, task = "wespeaker-cam++", "diarization"
        elif re.search(r"sense[-_]?voice", context):
            family, task, model_rank = "sensevoice-small", "asr", 3
        elif "embed" in context:
            task = "embedding"
    elif extension == ".gguf" or magic == b"GGUF":
        embedding = re.search(r"embed|(?:^|[/._-])(?:bge|e5|gte|nomic|minilm)(?:[/._-]|$)", context)
        task = "embedding" if embedding else "llm"
        engine, file_format = ("ollama" if source == "ollama" else "llama.cpp"), "gguf"
        if quant_match and name.endswith(quant_match[0]):
            family = slug(name[:quant_match.start()].rstrip("-_."))
    elif source == "ollama" and size > ORPHAN_MIN_SIZE:
        task, engine = "llm", "ollama"
    elif not orphan:
        return None

    if task == "asr" and whisper and engine in {"whisper.cpp", "openai-whisper"}:
        variant, language = whisper.groups()
        family = "whisper-" + variant + (language or "")
        model_rank = WHISPER_RANK[variant]

    precision = re.match(r"i?q(\d+)", quant)
    precision_rank = int(precision[1]) if precision else {"fp32": 32, "fp16": 16, "bf16": 16, "pt": 16}.get(quant, 0)
    rank = model_rank * 100 + precision_rank * 2 + int(not ephemeral)
    notes = ""
    if orphan:
        file_format = {b"lmgg": "ggml", b"ggml": "ggml", b"GGUF": "gguf"}.get(magic, file_format)
        if magic in (*GGML_MAGIC, b"GGUF"):
            notes = f"Interrupted download, magic {magic.decode()}"
        else:
            notes = f"Interrupted download, magic 0x{magic.hex()}"
    model_id = slug(f"{family}-{file_format if task == 'vad' else quant}")
    if orphan:
        model_id = slug(f"orphan-{path.name}")
    status = "orphan" if orphan else "ready" if is_valid_model_file(path, file_format) else "corrupt"
    return ModelAsset(
        model_id, str(path), os.path.realpath(path), size, source, family, quant, task, file_format, engine,
        rank, status=status, ephemeral=ephemeral, notes=notes,
        inode_key=inode_key(target), identity=file_identity(info),
        parent_identity=parent_identity, nlink=info.st_nlink,
    )


def _distinct_inode(candidate, other):
    try:
        live = inode_key(Path(other.real_path).stat())
        return not candidate.inode_key or tuple(candidate.inode_key) != live
    except OSError:
        return False


def persistent_replacement(candidate, other):
    return (
        other.status == "ready"
        and not other.ephemeral
        and (other.family, other.task, other.engine, other.format) ==
        (candidate.family, candidate.task, candidate.engine, candidate.format)
        and other.quality_rank >= candidate.quality_rank
        and other.real_path != candidate.real_path
        and os.path.realpath(other.path) == other.real_path
        and _distinct_inode(candidate, other)
        and is_valid_model_file(other.real_path, other.format)
    )


def inventory(assets):
    by_identity = {}
    ordered = sorted(assets, key=lambda asset: (
        asset.status == "orphan", asset.status == "corrupt", asset.ephemeral,
        asset.source_app != "huggingface", asset.path
    ))
    for asset in ordered:
        key = tuple(asset.inode_key) if asset.inode_key else asset.real_path
        primary = by_identity.setdefault(key, asset)
        if primary.path != asset.path and asset.path not in primary.aliases:
            primary.aliases.append(asset.path)

    assets = list(by_identity.values())
    persistent = [asset for asset in assets if not asset.ephemeral and asset.status == "ready"]
    used_ids = set()
    result = []
    for asset in assets:
        model_id = asset.id
        if model_id in used_ids:
            digest = hashlib.sha256(os.fsencode(asset.path)).hexdigest()[:16]
            model_id = f"{model_id}-{digest}"
        used_ids.add(model_id)

        status = asset.status
        if asset.ephemeral and status == "ready" and any(
            persistent_replacement(asset, other) for other in persistent
        ):
            status = "ephemeral_duplicate"
        advisory = (
            not asset.ephemeral and status == "ready" and asset.task == "asr"
            and asset.family.startswith("whisper-")
            and any(
                other.task == asset.task and other.family.startswith("whisper-")
                and other.quality_rank // 100 > asset.quality_rank // 100
                for other in persistent
            )
        )
        result.append(replace(asset, id=model_id, status=status, advisory_redundant=advisory))
    return sorted(result, key=lambda asset: asset.id)


def scan_models(paths=None, *, scan_roots=None, home=None, tmp_dir=None, registered=(),
                now=None, orphan_min_age_seconds=ORPHAN_MIN_AGE_SECONDS):
    paths = paths or Paths.from_env()
    home = Path(home or paths.home)
    hub_tmp = (home / ".cache/huggingface/hub/tmp").resolve()
    roots = scan_roots if scan_roots is not None else paths.scan_roots
    temporary = Path(tmp_dir or "/private/tmp")
    assets = []

    def add(path, source=None, *, ephemeral=False, orphan=False):
        asset = classify(path, source, ephemeral=ephemeral, orphan=orphan, home=home,
                         now=now, orphan_min_age_seconds=orphan_min_age_seconds)
        if asset:
            assets.append(asset)

    def collect(root, pattern, source=None, *, ephemeral=False, orphan=False):
        for path in root.glob(pattern):
            add(path, source, ephemeral=ephemeral, orphan=orphan)

    if roots is None:
        hub = home / ".cache/huggingface/hub"
        collect(hub, "models--*/snapshots/**/*", "huggingface")
        collect(hub / "tmp", "*", "huggingface", orphan=True)
        collect(home / ".cache/whisper", "*.pt", "openai-whisper")
        cache = home / "Library/Caches"
        collect(cache / "interview-transcriber", "*", "interview-transcriber")
        for name in ("vad", "models"):
            collect(cache / "screenpipe" / name, "**/*", "screenpipe")
        collect(cache / "llama.cpp", "**/*", "llama.cpp")
        collect(home / ".ollama/models/blobs", "*", "ollama")
        for pattern in ("ggml-*.bin", "*.gguf"):
            collect(temporary, pattern, "temporary", ephemeral=True)
    else:
        for root in roots:
            root = Path(root).expanduser()
            entries = root.rglob("*") if root.is_dir() else (root,)
            for path in entries:
                orphan = path.parent.resolve() == hub_tmp
                ephemeral = not orphan and path.parent.resolve() == temporary.resolve()
                add(path, ephemeral=ephemeral, orphan=orphan)
        if tmp_dir is not None:
            for pattern in ("ggml-*.bin", "*.gguf"):
                collect(temporary, pattern, "temporary", ephemeral=True)

    collect(paths.models_dir, "**/*", "edgemodel")
    for path in registered:
        add(path, "registered")
    return inventory(assets)
