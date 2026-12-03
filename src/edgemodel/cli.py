import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from .asr import transcribe
from .gc import apply_gc, build_gc_plan
from .paths import Paths
from .pull import list_catalog, pull_model
from .registry import (
    load_assets, load_profiles, read_registry, refresh_registry, registry_lock, resolve_profile, set_profile,
)
from .runtimes import probe_hardware, probe_runtimes
from .scanner import classify, scan_models


def json_output(parser):
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON")


def build_parser():
    parser = argparse.ArgumentParser(prog="em", description="Local edge model manager")
    parser.add_argument("--version", action="version", version="em 0.1.0")
    commands = parser.add_subparsers(dest="command", required=True)

    for name, help_text in (
        ("scan", "Scan local caches and update the registry and links"),
        ("list", "List model assets"),
        ("doctor", "Inspect available runtimes and hardware"),
        ("register", "Register existing model files without copying them"),
        ("resolve", "Resolve a capability profile"),
        ("gc", "Preview or apply a garbage collection plan"),
        ("pull", "List or download curated models"),
    ):
        json_output(commands.add_parser(name, help=help_text))
    commands.choices["register"].add_argument("files", nargs="+")
    commands.choices["resolve"].add_argument("name")
    commands.choices["list"].add_argument("--task")

    profile = commands.add_parser("profile", help="Manage capability profiles")
    profiles = profile.add_subparsers(dest="profile_command", required=True)
    json_output(profiles.add_parser("list"))
    show = profiles.add_parser("show")
    json_output(show)
    show.add_argument("name")
    edit = profiles.add_parser("set")
    edit.add_argument("name")
    edit.add_argument("--task")
    edit.add_argument("--engine")
    edit.add_argument("--format")
    edit.add_argument("--preferred", action="append", help="Model ID or glob, repeat in priority order")
    edit.add_argument("--vad-profile")
    edit.add_argument("--defaults", type=json.loads, help="JSON object of profile defaults")
    json_output(edit)

    gc = commands.choices["gc"]
    execution = gc.add_mutually_exclusive_group()
    execution.add_argument("--dry-run", action="store_true", help="Preview eligible files")
    execution.add_argument("--apply", action="store_true", help="Delete eligible files and refresh the registry")
    mode = gc.add_mutually_exclusive_group()
    mode.add_argument("--include-advisory", action="store_true", help="Include advisory files")
    mode.add_argument("--id", help="Select one eligible asset, including advisory candidates")

    pull = commands.choices["pull"]
    selection = pull.add_mutually_exclusive_group(required=True)
    selection.add_argument("--list", action="store_true")
    selection.add_argument("alias", nargs="?")

    asr = commands.add_parser("asr", help="Transcribe audio locally with whisper-cli")
    asr.add_argument("audio")
    asr.add_argument("--profile", default=os.environ.get("EDGEMODEL_PROFILE") or "asr.interview")
    asr.add_argument("--output-dir", default="transcripts")
    asr.add_argument("--language")
    asr.add_argument("--prompt")
    asr.add_argument("--start")
    asr.add_argument("--duration", type=float)
    asr.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 1))
    asr.add_argument("--cpu", action="store_true")
    asr.add_argument("--vad", action=argparse.BooleanOptionalAction, default=True)
    asr.add_argument("--force", action="store_true")
    asr.add_argument("--keep-wav", action="store_true")
    return parser


def emit(args, payload, lines):
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(*lines, sep="\n")


def show_assets(args, assets):
    emit(args, [asset.to_dict() for asset in assets], [
        f"{asset.id}\t{asset.task}\t{asset.status}\t{asset.path}" for asset in assets
    ])


def profiles_command(args, paths):
    if args.profile_command == "set":
        fields = ("task", "engine", "format", "preferred", "vad_profile", "defaults")
        changes = {field: getattr(args, field) for field in fields if getattr(args, field) is not None}
        if not changes:
            raise ValueError("Provide at least one field to update")
        if "defaults" in changes and not isinstance(changes["defaults"], dict):
            raise ValueError("--defaults must be a JSON object")
        with registry_lock(paths):
            profile = set_profile(paths, args.name, changes)
        payload = profile.to_dict()
    else:
        profiles = load_profiles(paths)
        if args.profile_command == "list":
            emit(args, {name: spec.to_dict() for name, spec in profiles.items()}, profiles)
            return
        if args.name not in profiles:
            raise ValueError(f"Unknown profile: {args.name}")
        payload = profiles[args.name].to_dict()
    emit(args, payload, [json.dumps(payload, ensure_ascii=False, indent=2)])


def gc_command(args, paths):
    def plan_current():
        registered = read_registry(paths).get("registered", [])
        assets = scan_models(paths, registered=registered)
        return assets, build_gc_plan(assets)

    deleted = []
    errors = []
    if args.apply:
        with registry_lock(paths):
            assets, plan = plan_current()
            try:
                deleted = apply_gc(assets, plan, include_advisory=args.include_advisory, model_id=args.id, errors=errors)
            finally:
                refresh_registry(paths)
    else:
        _, plan = plan_current()

    if args.id:
        plan.safe = [candidate for candidate in plan.safe if candidate.id == args.id]
        plan.advisory = [candidate for candidate in plan.advisory if candidate.id == args.id]
        if not plan.safe and not plan.advisory:
            raise ValueError(f"No GC candidate with ID: {args.id}")
    lines = ["Applied GC" if args.apply else "Dry run"]
    for label, candidates in (("safe", plan.safe), ("advisory", plan.advisory)):
        lines.extend(f"{label}\t{item.id}\t{item.size_bytes}\t{item.path}" for item in candidates)
    lines.extend(f"deleted\t{model_id}" for model_id in deleted)
    lines.extend(f"error\t{item['path']}\t{item['error']}" for item in errors)
    emit(args, plan.to_dict() | {"applied": args.apply, "deleted": deleted, "errors": errors}, lines)


def execute(args, paths):
    if args.command == "scan":
        with registry_lock(paths):
            assets = refresh_registry(paths)
        show_assets(args, assets)
    elif args.command == "list":
        assets = load_assets(paths)
        show_assets(args, [asset for asset in assets if not args.task or asset.task == args.task])
    elif args.command == "doctor":
        hardware = probe_hardware()
        runtimes = probe_runtimes(paths.home)
        emit(args, {"hardware": hardware.to_dict(), "runtimes": [item.to_dict() for item in runtimes]}, [
            f"{hardware.cpu} ({hardware.architecture}), Metal: {hardware.metal}",
            f"Memory bytes: {hardware.memory_bytes}, disk free bytes: {hardware.disk_free_bytes}",
            *(f"{item.name}\t{item.binary or 'missing'}\t{item.version or ''}" for item in runtimes),
        ])
    elif args.command == "resolve":
        result = resolve_profile(args.name, paths)
        emit(args, result.to_dict(), [result.model_path])
    elif args.command == "profile":
        profiles_command(args, paths)
    elif args.command == "register":
        files = [str(Path(path).expanduser().absolute()) for path in args.files]
        for path in files:
            if not classify(path):
                raise ValueError(f"Unreadable or unsupported model file: {path}")
        with registry_lock(paths):
            registered = list(dict.fromkeys([*read_registry(paths).get("registered", []), *files]))
            assets = refresh_registry(paths, registered)
        real_paths = {os.path.realpath(path) for path in files}
        show_assets(args, [asset for asset in assets if asset.real_path in real_paths])
    elif args.command == "gc":
        gc_command(args, paths)
    elif args.command == "pull":
        if args.list:
            assets = scan_models(paths, registered=read_registry(paths).get("registered", []))
            catalog = list_catalog(assets)
            emit(args, catalog, [
                f"{item['alias']}\t{'present' if item['present'] else 'missing'}\t{item['notes']}" for item in catalog
            ])
        else:
            with registry_lock(paths):
                destination = pull_model(args.alias, paths)
                refresh_registry(paths)
            emit(args, {"path": str(destination)}, [str(destination)])
    elif args.command == "asr":
        print(*transcribe(args, paths), sep="\n")


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        execute(args, Paths.from_env())
    except (OSError, ValueError, TypeError, KeyError, subprocess.CalledProcessError) as error:
        print(f"em: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
