"""Read-only inspection of earlier RNT snapshots."""

from __future__ import annotations

import datetime
from pathlib import Path

import click

from rnt.auth.lifecycle import resolve_project_root
from rnt.cli._io import EXIT, CliError, RntGroup, emit, guard, parse_positive_int_opt
from rnt.config import ProjectConfig
from rnt.sync.manifest import IgnoreRules
from rnt.sync.state import SnapshotStore


def _ctx() -> click.Context:
    return click.get_current_context()


def _project_paths(project_dir: Path | None = None) -> tuple[Path, Path, IgnoreRules, int]:
    root = resolve_project_root(project_dir, require_toml=False)
    cfg = ProjectConfig.load(root)
    sync_root = (root / cfg.sync_root).resolve()
    rnt_dir = root / ".rnt"
    auto_ignore: list[str] = []
    try:
        auto_ignore.append(str((root / cfg.output_dir).resolve().relative_to(sync_root)))
    except ValueError:
        pass
    ignore = IgnoreRules.merge(
        rntignore_path=sync_root / ".rntignore",
        extra_patterns=cfg.ignore_patterns,
        auto_ignore_dirs=auto_ignore,
    )
    return sync_root, rnt_dir, ignore, cfg.snapshot_retention


def _fmt_ts(ts: float) -> str:
    dt = datetime.datetime.fromtimestamp(ts)
    return dt.strftime("%Y-%m-%d %H:%M:%S")


@click.group("snapshot", cls=RntGroup)
def snapshot_group() -> None:
    """Inspect legacy RNT snapshots (read-only)."""


@snapshot_group.command("list")
@click.option("--limit", default=20, type=int, help="Max snapshots to display")
@click.option("--project-dir", type=click.Path(exists=True, path_type=Path), default=None)
def snapshot_list(limit: int, project_dir: Path | None) -> None:
    """List recorded snapshots for the current project."""
    ctx = _ctx()
    with guard(ctx):
        lim = parse_positive_int_opt(limit, "--limit")
        _, rnt_dir, _, retention = _project_paths(project_dir)
        rows = SnapshotStore(rnt_dir, max_snapshots=retention).list_snapshots(limit=lim or 20)

        def human() -> None:
            if not rows:
                click.echo("No snapshots recorded yet.")
                return
            click.echo(f"{'REVISION':14} {'CREATED':20} {'CHANGES':14} {'STATE'}")
            for row in rows:
                click.echo(
                    f"{row['rev']:14} {_fmt_ts(row['created_at']):20} "
                    f"{row.get('summary', ''):14} {row.get('state', '')}"
                )

        emit(ctx, {"snapshots": rows}, human)


@snapshot_group.command("show")
@click.argument("revision")
@click.option("--project-dir", type=click.Path(exists=True, path_type=Path), default=None)
def snapshot_show(revision: str, project_dir: Path | None) -> None:
    """Show tracked files inside a snapshot revision."""
    ctx = _ctx()
    with guard(ctx):
        _, rnt_dir, _, retention = _project_paths(project_dir)
        try:
            doc = SnapshotStore(rnt_dir, max_snapshots=retention).get_snapshot(revision)
        except (FileNotFoundError, ValueError) as exc:
            raise CliError("not_found", str(exc), EXIT.NOT_FOUND)

        def human() -> None:
            click.echo(f"Revision: {doc['rev']}  ({_fmt_ts(doc['created_at'])})")
            if doc.get("run_id"):
                click.echo(f"Run ID:   {doc['run_id']}")
            files = doc.get("files") or {}
            click.echo(f"Files:    {len(files)}")
            for rel, meta in sorted(files.items()):
                click.echo(f"  {rel:48} {meta['size']:>8} B  {meta['sha256'][:12]}")

        emit(ctx, doc, human)


@snapshot_group.command("diff")
@click.argument("rev_a")
@click.argument("rev_b", required=False, default=None)
@click.option("--project-dir", type=click.Path(exists=True, path_type=Path), default=None)
def snapshot_diff(rev_a: str, rev_b: str | None, project_dir: Path | None) -> None:
    """Diff two revisions (or compare REV_A against current working files)."""
    ctx = _ctx()
    with guard(ctx):
        sync_root, rnt_dir, ignore, retention = _project_paths(project_dir)
        try:
            res = SnapshotStore(rnt_dir, max_snapshots=retention).diff_snapshots(
                rev_a, rev_b, sync_root=sync_root, ignore=ignore
            )
        except (FileNotFoundError, ValueError) as exc:
            raise CliError("not_found", str(exc), EXIT.NOT_FOUND)

        def human() -> None:
            click.echo(f"Diff {res['from']} -> {res['to']}: {res['summary']}")
            for patch in res["patches"].values():
                click.echo(patch, nl=False)

        emit(ctx, res, human)


def register_snapshot_commands(cli: click.Group) -> None:
    cli.add_command(snapshot_group)
