import fcntl
import hashlib
import os
import shutil
from dataclasses import asdict
from pathlib import Path
from urllib.request import urlopen

from .catalog import CATALOG
from .scanner import is_valid_model_file


def _valid(path, model):
    if not is_valid_model_file(path, model.format):
        return False
    if model.sha256 is None:
        return True
    try:
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest() == model.sha256.lower()
    except OSError:
        return False


def list_catalog(assets):
    return [
        {"alias": alias, **asdict(model), "present": any(
            asset.status == "ready" and not asset.ephemeral
            and (asset.id == alias or Path(asset.path).name == model.filename)
            and (asset.task, asset.engine, asset.format) == (model.task, model.engine, model.format)
            and _valid(Path(asset.path), model)
            for asset in assets
        )}
        for alias, model in CATALOG.items()
    ]


def pull_model(alias, paths, *, opener=None):
    if alias not in CATALOG:
        raise ValueError(f"Unknown model alias: {alias}. Run em pull --list.")
    model = CATALOG[alias]
    paths.models_dir.mkdir(parents=True, exist_ok=True)
    destination = paths.models_dir / model.filename
    with (paths.models_dir / ".pull.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _download(alias, model, destination, opener or urlopen)


def _download(alias, model, destination, opener):
    if _valid(destination, model):
        return destination

    partial = destination.with_name(destination.name + ".part")
    partial.unlink(missing_ok=True)
    with partial.open("xb") as output:
        try:
            with opener(model.url, timeout=60) as response:
                shutil.copyfileobj(response, output, length=1024 * 1024)
                expected = response.headers.get("Content-Length")
            size = output.tell()
            if not size or (expected and size != int(expected)):
                raise ValueError(f"Incomplete download for {alias}: received {size} bytes")
            output.flush()
            os.fsync(output.fileno())
            output.close()
            if not _valid(partial, model):
                raise ValueError(f"Invalid {model.format.upper()} download for {alias}")
            os.replace(partial, destination)
        finally:
            partial.unlink(missing_ok=True)
    return destination
