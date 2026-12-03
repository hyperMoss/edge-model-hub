import os
import stat
from pathlib import Path

from .models import GcCandidate, GcPlan
from .scanner import file_identity, inode_key, is_valid_model_file, persistent_replacement


def _regular(asset):
    return asset.identity and stat.S_ISREG(asset.identity[2])


def _can_remove(asset, assets, advisory):
    if not _regular(asset):
        return False
    if any(
        other.id != asset.id and other.advisory_redundant and other.id not in advisory
        and other.real_path == asset.real_path
        for other in assets
    ):
        return False
    if asset.status == "orphan" or asset.advisory_redundant and asset.id in advisory:
        return True
    return asset.status == "ephemeral_duplicate" and any(
        persistent_replacement(asset, other) for other in assets
    )


def build_gc_plan(assets):
    plan = GcPlan()
    for asset in assets:
        if not _regular(asset):
            continue
        candidate = GcCandidate(
            asset.id, asset.path, asset.size_bytes, asset.status,
            asset.size_bytes if asset.nlink == 1 else 0, asset.identity,
        )
        if asset.advisory_redundant:
            candidate.reason = "advisory_redundant"
            plan.advisory.append(candidate)
        elif _can_remove(asset, assets, ()):
            plan.safe.append(candidate)
    return plan


def _group(asset):
    language = "en" if asset.family.endswith(".en") else "multilingual"
    return asset.task, asset.engine, language


def _unlink(asset, candidate):
    if not candidate.identity or tuple(candidate.identity) != tuple(asset.identity):
        return False
    path = Path(asset.path)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        if not asset.parent_identity or inode_key(os.fstat(fd)) != tuple(asset.parent_identity):
            return False
        info = os.stat(path.name, dir_fd=fd, follow_symlinks=False)
        if not stat.S_ISREG(info.st_mode) or file_identity(info) != tuple(candidate.identity):
            return False
        os.unlink(path.name, dir_fd=fd)
        return True
    finally:
        os.close(fd)


def apply_gc(assets, plan, *, include_advisory=False, model_id=None, errors=None):
    if errors is None:
        errors = []
    if model_id and not any(item.id == model_id for item in (*plan.safe, *plan.advisory)):
        raise ValueError(f"No GC candidate with ID: {model_id}")
    advisory = {
        item.id for item in plan.advisory
        if item.id == model_id or include_advisory and model_id is None
    }
    by_id = {asset.id: asset for asset in assets}
    safe_ids = {item.id for item in plan.safe}
    deleted = []
    for item in (*plan.advisory, *plan.safe):
        asset = by_id.get(item.id)
        if not asset or asset.path != item.path or model_id and item.id != model_id:
            continue
        if not _can_remove(asset, by_id.values(), advisory):
            continue
        if item.id in advisory and model_id is None and not any(
            other.id != asset.id and other.id not in safe_ids and _group(other) == _group(asset)
            and other.status in {"ready", "ephemeral_duplicate"}
            and os.path.realpath(other.path) == other.real_path
            and is_valid_model_file(other.real_path, other.format)
            for other in by_id.values()
        ):
            continue
        try:
            if _unlink(asset, item):
                deleted.append(item.id)
                del by_id[item.id]
        except OSError as exc:
            errors.append({"id": item.id, "path": item.path, "error": str(exc)})
    return deleted
