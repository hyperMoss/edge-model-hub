import os
import json
from dataclasses import replace

import pytest

from edgemodel import cli, registry
from edgemodel.gc import apply_gc, build_gc_plan
from edgemodel.paths import Paths
from edgemodel.scanner import ORPHAN_MIN_SIZE, scan_models


@pytest.fixture
def gc_models(sandbox, write_file, monkeypatch):
    monkeypatch.delenv("EDGEMODEL_SCAN_ROOTS")
    temp = sandbox.home / "tmp"
    duplicate = write_file(temp / "ggml-large-v3-turbo-q5_0.bin")
    replacement = write_file(sandbox.models_dir / "ggml-large-v3-turbo-q8_0.bin")
    advisory = write_file(sandbox.home / ".cache/whisper/small.pt")
    orphan = write_file(sandbox.home / ".cache/huggingface/hub/tmp/partial", b"lmgg")
    with orphan.open("r+b") as stream:
        stream.truncate(ORPHAN_MIN_SIZE + 1)
    os.utime(orphan, (1, 1))
    for module in (cli, registry):
        monkeypatch.setattr(module, "scan_models", lambda paths, **kwargs: scan_models(paths, tmp_dir=temp, **kwargs))
    return {item.name: item for item in (duplicate, replacement, advisory, orphan)}


def test_default_dry_run_and_apply(sandbox, gc_models, capsys):
    assert cli.main(["gc", "--json"]) == 0
    dry = json.loads(capsys.readouterr().out)
    assert cli.main(["gc", "--dry-run", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == dry
    with pytest.raises(SystemExit) as conflict:
        cli.build_parser().parse_args(["gc", "--dry-run", "--apply"])
    assert conflict.value.code == 2
    capsys.readouterr()
    assert not dry["applied"] and dry["deleted"] == []
    assert len(dry["safe"]) == 2 and len(dry["advisory"]) == 1
    assert all(path.is_file() for path in gc_models.values())
    assert not sandbox.registry_path.exists()

    assert cli.main(["gc", "--apply", "--json"]) == 0
    applied = json.loads(capsys.readouterr().out)
    assert set(applied["deleted"]) == {item["id"] for item in dry["safe"]}
    assert not gc_models["partial"].exists()
    assert not gc_models["ggml-large-v3-turbo-q5_0.bin"].exists()
    assert gc_models["small.pt"].exists()
    assets = registry.read_registry(sandbox)["assets"]
    assert {asset["id"] for asset in assets} == {"whisper-small-pt", "whisper-large-v3-turbo-q8_0"}
    assert (sandbox.links_dir / "whisper-small-pt.pt").is_symlink()


@pytest.mark.parametrize("failure", ["removed", "empty", "sole-task"])
def test_replacement_required_at_plan_and_apply(gc_models, failure):
    assets = cli.scan_models(Paths.from_env())
    plan = build_gc_plan(assets)
    duplicate = next(asset for asset in assets if asset.status == "ephemeral_duplicate")
    replacement = gc_models["ggml-large-v3-turbo-q8_0.bin"]
    if failure == "removed":
        replacement.unlink()
    elif failure == "empty":
        replacement.write_bytes(b"")
    else:
        assets = [replace(asset, task="unknown") if asset.path == str(replacement) else asset for asset in assets]
    assert duplicate.id not in {item.id for item in build_gc_plan(assets).safe}
    assert apply_gc(assets, plan, model_id=duplicate.id) == []
    assert gc_models["ggml-large-v3-turbo-q5_0.bin"].is_file()


@pytest.mark.parametrize("selection", ["--id", "--include-advisory"])
def test_advisory_deletion_requires_explicit_selection(gc_models, capsys, selection):
    options = [selection, "whisper-small-pt"] if selection == "--id" else [selection]
    assert cli.main(["gc", *options]) == 0
    assert all(path.exists() for path in gc_models.values())
    capsys.readouterr()
    assert cli.main(["gc", "--apply", "--json", *options]) == 0
    deleted = json.loads(capsys.readouterr().out)["deleted"]
    assert ("whisper-small-pt" in deleted) == (selection == "--id")
    assert gc_models["small.pt"].exists() == (selection != "--id")
    assert gc_models["ggml-large-v3-turbo-q8_0.bin"].exists()
    if selection == "--id":
        assert deleted == ["whisper-small-pt"]
        assert gc_models["partial"].exists()


def test_gc_respects_advisory_alias_and_refuses_directory(gc_models):
    assets = cli.scan_models(Paths.from_env())
    plan = build_gc_plan(assets)
    orphan = next(asset for asset in assets if asset.status == "orphan")
    path = gc_models["partial"]
    protected = path.with_name("protected.pt")
    protected.symlink_to(path)
    advisory = next(asset for asset in assets if asset.advisory_redundant)
    assets = [replace(advisory, path=str(protected), real_path=str(path)) if asset == advisory else asset for asset in assets]
    assert orphan.id not in {item.id for item in build_gc_plan(assets).safe}
    assert apply_gc(assets, plan, model_id=orphan.id) == []
    assert protected.is_symlink() and path.is_file()
    path.unlink()
    path.mkdir()
    assert apply_gc(assets, plan, model_id=orphan.id) == []
    assert path.is_dir()
