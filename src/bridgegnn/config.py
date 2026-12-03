"""Load config/p2.yaml and resolve paths (mirrors bridgedx.config)."""
from __future__ import annotations

import os
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "config" / "p2.yaml"


def load(path: Path | str | None = None) -> dict:
    """The parsed config/p2.yaml (or the YAML file at `path`): every pipeline parameter, each with its reason."""
    with open(path or DEFAULT_CONFIG) as f:
        return yaml.safe_load(f)


def p1_repo(cfg: dict | None = None) -> Path:
    """Absolute path of the frozen Project 1 repository (paths.p1_repo, relative to this repository's root)."""
    cfg = cfg or load()
    return (REPO_ROOT / cfg["paths"]["p1_repo"]).resolve()


def p1_outputs(cfg: dict | None = None) -> Path:
    """Absolute path of the read-only Project 1 outputs (paths.p1_outputs): labels, split, graphs, bridges, node features."""
    cfg = cfg or load()
    return (REPO_ROOT / cfg["paths"]["p1_outputs"]).resolve()


def p1_config(cfg: dict | None = None) -> dict:
    """The frozen Project 1 config (option_a.yaml), for the P1 helpers that need it."""
    from bridgedx import config as p1c

    return p1c.load(p1_repo(cfg) / "config" / "option_a.yaml")


def data_dir(cfg: dict | None = None) -> Path:
    """Folder with the EHRShot CSVs: the directory in the environment variable paths.data_env, else paths.data_default."""
    cfg = cfg or load()
    env = os.environ.get(cfg["paths"]["data_env"])
    p = Path(env) if env else (REPO_ROOT / cfg["paths"]["data_default"])
    return p.resolve()


def outputs_dir(cfg: dict | None = None) -> Path:
    """The Project 2 outputs directory (paths.outputs under the repository root), created when it does not exist yet."""
    cfg = cfg or load()
    p = REPO_ROOT / cfg["paths"]["outputs"]
    p.mkdir(parents=True, exist_ok=True)
    return p
