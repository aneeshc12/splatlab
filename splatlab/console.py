"""Shared pretty-output helpers for every pipeline stage.

Thin wrapper around `rich` so stages get consistent banners, progress bars, and
summaries. Falls back to plain prints if `rich` is unavailable, so importing this
never hard-fails a headless run.

Usage::

    from splatlab.console import stage, info, ok, warn, track, summary

    with stage("SfM", "Recovering camera poses with COLMAP + glomap"):
        for img in track(images, "matching"):
            ...
    summary("SfM complete", {"images": 120, "registered": 118})
"""
from __future__ import annotations

import contextlib
from typing import Iterable, Mapping, TypeVar

try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.progress import (
        BarColumn,
        MofNCompleteColumn,
        Progress,
        TextColumn,
        TimeElapsedColumn,
    )
    from rich.table import Table

    _console = Console()
    _HAS_RICH = True
except Exception:  # pragma: no cover - rich is a declared dep, but stay safe
    _console = None
    _HAS_RICH = False

T = TypeVar("T")


def info(msg: str) -> None:
    if _HAS_RICH:
        _console.print(f"[cyan]>[/cyan] {msg}")
    else:
        print(f"> {msg}")


def ok(msg: str) -> None:
    if _HAS_RICH:
        _console.print(f"[green][ok][/green] {msg}")
    else:
        print(f"[ok] {msg}")


def warn(msg: str) -> None:
    if _HAS_RICH:
        _console.print(f"[yellow]![/yellow] {msg}")
    else:
        print(f"[warn] {msg}")


def error(msg: str) -> None:
    if _HAS_RICH:
        _console.print(f"[red]X[/red] {msg}")
    else:
        print(f"[error] {msg}")


@contextlib.contextmanager
def stage(name: str, subtitle: str = ""):
    """Print a banner around a pipeline stage and report its duration."""
    import time

    if _HAS_RICH:
        _console.print(Panel.fit(f"[bold]{name}[/bold]" + (f"\n{subtitle}" if subtitle else ""),
                                 border_style="cyan"))
    else:
        print(f"\n==== {name} ====" + (f"  {subtitle}" if subtitle else ""))
    t0 = time.time()
    try:
        yield
    finally:
        dt = time.time() - t0
        ok(f"{name} finished in {dt:.1f}s")


def track(iterable: Iterable[T], description: str = "working") -> Iterable[T]:
    """Progress-bar wrapper for an iterable (rich Progress, tqdm-like fallback)."""
    if _HAS_RICH:
        items = list(iterable)
        with Progress(
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            console=_console,
            transient=True,
        ) as progress:
            task = progress.add_task(description, total=len(items))
            for item in items:
                yield item
                progress.advance(task)
    else:
        for item in iterable:
            yield item


def summary(title: str, fields: Mapping[str, object]) -> None:
    """Print a small key/value summary table."""
    if _HAS_RICH:
        table = Table(title=title, show_header=False, border_style="green")
        for k, v in fields.items():
            table.add_row(str(k), str(v))
        _console.print(table)
    else:
        print(f"-- {title} --")
        for k, v in fields.items():
            print(f"   {k}: {v}")
