"""Project configuration from rnt.toml.

Defines project-level settings: optional nonsecret requested target notebook_url,
sync root, remote root, ignore patterns, symlink policy, snapshot retention,
bootstrap commands, and output directories.
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

if sys.version_info >= (3, 11):
    import tomllib
else:
    try:
        import tomli as tomllib  # type: ignore[no-redef]
    except ImportError:
        tomllib = None  # type: ignore[assignment]


@dataclass
class ProjectConfig:
    """Parsed rnt.toml configuration."""

    name: str = "untitled"
    notebook_url: str | None = None
    sync_root: str = "."
    remote_root: str = "/kaggle/working/src"
    output_dir: str = "./outputs"
    remote_output_dir: str = "/kaggle/working"
    ignore_patterns: list[str] = field(default_factory=list)
    follow_symlinks: bool = False
    snapshot_retention: int = 100
    bootstrap_commands: list[str] = field(default_factory=list)
    bootstrap_script: str | None = None
    autoreload: bool = False

    @classmethod
    def load(cls, project_dir: Path | str) -> ProjectConfig:
        """Load config from rnt.toml in the given directory."""
        config_path = Path(project_dir) / "rnt.toml"
        if not config_path.is_file():
            logger.debug("No rnt.toml found, using defaults")
            return cls()

        if tomllib is None:
            logger.warning("tomli not installed; using default config")
            return cls()

        with open(config_path, "rb") as f:
            data = tomllib.load(f)

        project = data.get("project", {})
        sync = data.get("sync", {})
        bootstrap = data.get("bootstrap", {})

        nb_raw = project.get("notebook_url")
        nb_url = str(nb_raw).strip() if isinstance(nb_raw, str) and nb_raw.strip() else None

        return cls(
            name=project.get("name", "untitled"),
            notebook_url=nb_url,
            sync_root=sync.get("root", "."),
            remote_root=sync.get("remote_root", "/kaggle/working/src"),
            output_dir=project.get("output_dir", "./outputs"),
            remote_output_dir=sync.get("remote_output_dir", "/kaggle/working"),
            ignore_patterns=sync.get("ignore", []),
            follow_symlinks=bool(sync.get("follow_symlinks", False)),
            snapshot_retention=int(sync.get("snapshot_retention", 100)),
            bootstrap_commands=bootstrap.get("setup", []),
            bootstrap_script=bootstrap.get("script"),
            autoreload=bootstrap.get("autoreload", False),
        )


_DEFAULT_RNT_TOML = '''\
[project]
name = "{name}"
{notebook_line}output_dir = "./outputs"

[sync]
root = "."
remote_root = "/kaggle/working/{name}"
# ignore = ["data/", "*.csv", "*.pt"]
# snapshot_retention = 100

[bootstrap]
# Executed only when requested explicitly (`rnt up --setup` or `rnt restart`), never on reconnect.
setup = [
    "import sys; sys.path.insert(0, '/kaggle/working/{name}')",
]
autoreload = false
# script = "bootstrap.py"
'''


def init_config(project_dir: Path | str, name: str = "", *, notebook_url: str | None = None) -> Path:
    """Create a default rnt.toml in the project directory without overwriting existing config."""
    root = Path(project_dir)
    config_path = root / "rnt.toml"
    if config_path.exists():
        return config_path

    notebook_line = ""
    if notebook_url:
        from rnt.auth.launcher import parse_notebook_url

        ref = parse_notebook_url(notebook_url)
        notebook_line = f'notebook_url = "{ref.canonical_url}"\n'

    project_name = name or root.name
    config_path.write_text(
        _DEFAULT_RNT_TOML.format(name=project_name, notebook_line=notebook_line),
        encoding="utf-8",
    )
    return config_path
