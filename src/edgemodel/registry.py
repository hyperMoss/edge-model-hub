import fcntl
import json
import os
import tempfile
from contextlib import contextmanager
from fnmatch import fnmatchcase
from pathlib import Path

from .models import ModelAsset, ProfileSpec, ResolvedProfile
from .runtimes import find_binary
from .scanner import file_identity, is_valid_model_file, persistent_replacement, readable_size, scan_models, slug

WHISPER_PREFERENCE = ["whisper-large-v3-turbo-q8_0", "whisper-large-v3-turbo-q5_0"]
DEFAULT_PROFILES = {
    "asr.interview": ProfileSpec(
        "asr", "whisper.cpp", "ggml", WHISPER_PREFERENCE, "vad.whisper",
        {"language": "zh", "beam_size": 5, "best_of": 5, "chunk_seconds": 180, "overlap_seconds": 5},
    ),
    "asr.fast": ProfileSpec(
        "asr", preferred=["sensevoice-small*", *WHISPER_PREFERENCE],
        defaults={"language": "zh", "beam_size": 1, "best_of": 1},
    ),
    "vad.whisper": ProfileSpec("vad", "whisper.cpp", "ggml"),
    "vad.onnx": ProfileSpec("vad", "onnxruntime", "onnx"),
    "diarization.default": ProfileSpec("diarization", "onnxruntime", "onnx"),
    "llm.local": ProfileSpec("llm", "llama.cpp", "gguf"),
    "embedding.local": ProfileSpec("embedding", "llama.cpp", "gguf"),
}
BINARIES = {
    "whisper.cpp": "whisper-cli",
    "openai-whisper": "whisper",
    "llama.cpp": "llama-cli",
    "ollama": "ollama",
    "onnxruntime": "sherpa-onnx-offline",
}


@contextmanager
def registry_lock(paths):
    paths.config_dir.mkdir(parents=True, exist_ok=True)
    with (paths.config_dir / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def read_json(path, default):
    try:
        with path.open(encoding="utf-8") as stream:
            return json.load(stream)
    except FileNotFoundError:
        return default


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def read_registry(paths):
    document = read_json(paths.registry_path, {"schema_version": 1, "assets": [], "registered": []})
    if document.get("schema_version") != 1:
        raise ValueError(f"Unsupported registry schema in {paths.registry_path}")
    return document


def load_assets(paths):
    if not paths.registry_path.exists():
        return scan_models(paths)
    return [ModelAsset.from_dict(asset) for asset in read_registry(paths)["assets"]]


def link_path(paths, asset):
    extension = Path(asset.path).suffix
    return paths.links_dir / f"{slug(asset.id)}{extension}"


def readable_asset_path(asset):
    return next(
        (path for path in (asset.path, asset.real_path)
         if is_valid_model_file(path, asset.format) and os.path.realpath(path) == asset.real_path),
        None,
    )


def _link_identity(link):
    try:
        return list(file_identity(link.lstat()))
    except FileNotFoundError:
        return None


def synchronize_links(paths, assets, managed_links=(), managed_link_identities=None):
    paths.links_dir.mkdir(parents=True, exist_ok=True)
    desired = {}
    for asset in assets:
        if asset.status != "ready" or asset.ephemeral:
            continue
        target = readable_asset_path(asset)
        if target:
            desired[link_path(paths, asset)] = target

    owned = set()
    for name in managed_links:
        if Path(name).name != name:
            continue
        link = paths.links_dir / name
        if managed_link_identities is None or _link_identity(link) == managed_link_identities.get(name):
            owned.add(link)
    for link in owned - desired.keys():
        if link.is_symlink():
            link.unlink()

    managed = []
    for link, target in desired.items():
        if not os.path.lexists(link):
            try:
                link.symlink_to(target)
            except FileExistsError:
                continue
        elif link in owned and link.is_symlink():
            if os.readlink(link) != target:
                with tempfile.TemporaryDirectory(prefix=".link-", dir=paths.links_dir) as directory:
                    temporary = Path(directory) / link.name
                    temporary.symlink_to(target)
                    os.replace(temporary, link)
        else:
            continue
        managed.append(link.name)
    return sorted(managed)


def refresh_registry(paths, registered=None):
    registry = read_registry(paths)
    if registered is None:
        registered = registry.get("registered", [])
    assets = scan_models(paths, registered=registered)
    managed_links = synchronize_links(
        paths, assets, registry.get("managed_links", []), registry.get("managed_link_identities"),
    )
    write_json(paths.registry_path, {
        "schema_version": 1,
        "assets": [asset.to_dict() for asset in assets],
        "registered": registered,
        "managed_links": managed_links,
        "managed_link_identities": {
            name: _link_identity(paths.links_dir / name) for name in managed_links
        },
    })
    return assets


def profile_overrides(paths):
    document = read_json(paths.profiles_path, {"schema_version": 1, "profiles": {}})
    if document.get("schema_version") != 1:
        raise ValueError(f"Unsupported profiles schema in {paths.profiles_path}")
    return document["profiles"]


def merge_profile(base, changes):
    return base | changes | {"defaults": base.get("defaults", {}) | changes.get("defaults", {})}


def validate_profile(name, document):
    spec = ProfileSpec.from_dict(document)
    if spec.task not in {"asr", "vad", "diarization", "llm", "embedding", "unknown"}:
        raise ValueError(f"Invalid task in profile {name}: {spec.task}")
    if not isinstance(spec.preferred, list) or not all(isinstance(item, str) for item in spec.preferred):
        raise ValueError(f"Profile {name} requires a list of model preferences")
    required = {key: DEFAULT_PROFILES[name].to_dict()[key] for key in ("task", "engine", "format")} if name in {
        "asr.interview", "vad.whisper", "vad.onnx"
    } else {}
    for key, value in required.items():
        if document.get(key) != value:
            raise ValueError(f"Profile {name} requires {key}={value}")
    return spec


def load_profiles(paths):
    profiles = {name: spec.to_dict() for name, spec in DEFAULT_PROFILES.items()}
    for name, changes in profile_overrides(paths).items():
        profiles[name] = merge_profile(profiles.get(name, {}), changes)
    return {name: validate_profile(name, spec) for name, spec in profiles.items()}


def set_profile(paths, name, changes):
    overrides = profile_overrides(paths)
    profiles = load_profiles(paths)
    current = profiles[name].to_dict() if name in profiles else {}
    spec = validate_profile(name, merge_profile(current, changes))
    overrides[name] = merge_profile(overrides.get(name, {}), changes)
    write_json(paths.profiles_path, {"schema_version": 1, "profiles": overrides})
    return spec


def choose_assets(spec, assets):
    candidates = [
        asset for asset in assets
        if (asset.status == "ready" or asset.status == "ephemeral_duplicate" and not any(
            persistent_replacement(asset, other) for other in assets
        )) and asset.task == spec.task
        and (spec.engine is None or spec.engine == asset.engine)
        and (spec.format is None or spec.format == asset.format)
        and readable_asset_path(asset)
    ]

    def priority(asset):
        preference = next(
            (index for index, pattern in enumerate(spec.preferred) if fnmatchcase(asset.id, pattern)),
            len(spec.preferred),
        )
        return asset.ephemeral, preference, -asset.quality_rank, asset.id

    return sorted(candidates, key=priority)


def select_path(paths, asset):
    link = link_path(paths, asset)
    if link.is_symlink() and readable_size(link) and os.path.realpath(link) == asset.real_path:
        return str(link)
    return asset.real_path


def binary_name(asset):
    if asset.engine == "llama.cpp" and asset.task == "embedding":
        return "llama-embedding"
    if asset.engine == "onnxruntime" and asset.task == "vad":
        return "sherpa-onnx-vad"
    if asset.engine == "onnxruntime" and asset.task == "diarization":
        return "sherpa-onnx-offline-speaker-diarization"
    return BINARIES.get(asset.engine)


def resolve_profile(name, paths, *, assets=None, profiles=None, binary_lookup=None):
    profiles = load_profiles(paths) if profiles is None else profiles
    if name not in profiles:
        raise ValueError(f"Unknown profile: {name}")
    spec = profiles[name]
    assets = load_assets(paths) if assets is None else assets
    binary_lookup = binary_lookup or (lambda runtime: find_binary(runtime, paths.home))
    candidates = choose_assets(spec, assets)
    missing = set()
    for asset in candidates:
        if name == "asr.fast" and asset.engine != "whisper.cpp" and asset.family != "sensevoice-small":
            continue
        if asset.task == "vad" and asset.engine == "whisper.cpp" and not whisper_vad(asset):
            continue
        runtime = binary_name(asset)
        binary = binary_lookup(runtime) if runtime else None
        if binary:
            break
        missing.add(runtime or asset.engine)
    else:
        if missing:
            raise ValueError(f"No runtime binary for profile {name}: {', '.join(sorted(missing))}")
        raise ValueError(f"No matching ready model for profile {name}. Run em scan or em pull --list.")

    vad_path = None
    vad_spec = profiles.get(spec.vad_profile)
    if vad_spec and asset.engine == "whisper.cpp":
        for vad in choose_assets(vad_spec, assets):
            if whisper_vad(vad):
                vad_path = select_path(paths, vad)
                break
    return ResolvedProfile(
        name, asset.task, asset.engine, binary, asset.id, select_path(paths, asset),
        asset.real_path, vad_path, asset.ephemeral, spec.defaults.copy(),
    )


def whisper_vad(asset):
    return (
        asset.task == "vad" and asset.engine == "whisper.cpp" and asset.format == "ggml"
        and Path(asset.real_path).suffix.lower() != ".onnx"
        and is_valid_model_file(asset.real_path, "ggml")
    )
