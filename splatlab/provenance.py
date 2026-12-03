"""Provenance records: which splatlab code, run how, produced a scene's files.

Every CLI invocation appends one JSON line to `<scene>/_tools/logs/provenance.jsonl`
when it starts and one when it ends (see `cli.main`). Viewer-side steps that are not
CLI commands (the mesh-region crop) append their own record through `append`. Export
also stamps the record into the USD's `customLayerData["splatlab"]`, so the asset
carries it wherever it is copied.

Records are append-only and never read back by the pipeline: a failure to write one
warns and is otherwise ignored -- provenance must never stop a stage.

Fields: `time` (UTC ISO-8601), `event` (start / end / a viewer step), `command`,
`argv`, `cwd`, `splatlab_version`, `git_commit`, `git_dirty` (None when the source tree
is not a git checkout), plus `exit_code` / `seconds` on `end`, plus any step-specific
extras. No host or user names are recorded.
"""
from __future__ import annotations

import datetime as _dt
import functools
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
LOG_RELPATH = Path("_tools") / "logs" / "provenance.jsonl"


@functools.lru_cache(maxsize=1)
def code_version() -> dict[str, Any]:
    """splatlab version and, when run from a git checkout, its commit and dirty flag."""
    from . import __version__

    out: dict[str, Any] = {"splatlab_version": __version__, "git_commit": None, "git_dirty": None}
    try:
        def git(*args: str) -> str:
            return subprocess.run(
                ["git", "-C", str(REPO_ROOT), *args], capture_output=True, text=True,
                timeout=10, check=True,
            ).stdout.strip()

        out["git_commit"] = git("rev-parse", "HEAD")
        # only tracked files count: untracked scratch must not mark every run dirty
        out["git_dirty"] = bool(git("status", "--porcelain", "--untracked-files=no"))
    except (OSError, subprocess.SubprocessError):
        pass
    return out


def find_scene_dir(path: str | os.PathLike | None) -> Path | None:
    """The scene directory at or above `path`: the first one holding `sparse/` or `images/`."""
    if path is None:
        return None
    p = Path(path).expanduser().resolve()
    for cand in (p, *p.parents):
        if (cand / "sparse").is_dir() or (cand / "images").is_dir():
            return cand
    return None


def log_path_for(path: str | os.PathLike | None) -> Path | None:
    """Where records about `path` go: `<scene>/_tools/logs/provenance.jsonl`, or, when
    `path` is not inside a scene, a `provenance.jsonl` beside it."""
    scene = find_scene_dir(path)
    if scene is not None:
        return scene / LOG_RELPATH
    if path is None:
        return None
    p = Path(path).expanduser().resolve()
    base = p if p.is_dir() else p.parent
    return base / "provenance.jsonl" if base.is_dir() else None


def record(event: str, command: str | None = None, argv: list[str] | None = None,
           **extra: Any) -> dict[str, Any]:
    """Build a provenance record (does not write it)."""
    rec: dict[str, Any] = {
        "time": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "event": event,
        "command": command,
        "argv": list(sys.argv[1:] if argv is None else argv),
        "cwd": os.getcwd(),
        **code_version(),
    }
    rec.update(extra)
    return rec


def append(log_path: Path | None, rec: dict[str, Any]) -> None:
    """Append one record as a JSON line. Never raises."""
    if log_path is None:
        return
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, default=str) + "\n")
    except OSError as e:
        print(f"[!] could not write provenance record to {log_path}: {e}", file=sys.stderr)


# The path argument each command acts on; its scene is where the record goes.
_TARGET_ATTR = {
    "frames": "scene", "sfm": "scene", "depth": "scene", "features": "scene",
    "train": "scene", "crop": "ckpt", "mesh": "model", "segment": "model",
    "export": "out", "view": None,
}


def target_path(args) -> str | None:
    """The path a parsed CLI namespace acts on (None for commands that write nothing)."""
    if getattr(args, "command", None) == "export":
        # --verify-only writes nothing; a plain export writes beside --out, else beside the splat
        if getattr(args, "verify_only", None):
            return None
        return args.out or args.splat
    # a command told where to write logs there, so its record follows its output
    if getattr(args, "command", None) in ("crop", "segment") and getattr(args, "out_dir", None):
        return args.out_dir
    attr = _TARGET_ATTR.get(getattr(args, "command", None))
    return getattr(args, attr, None) if attr else None
