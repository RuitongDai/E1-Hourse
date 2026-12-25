"""Configuration loaders shared by the simulation and hardware backends."""

from pathlib import Path

import yaml


def load_control_config(path: Path, profile: str | None = None) -> dict:
    """Load the single control config and overlay an optional backend profile."""

    data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"Expected a mapping in {path}")
    profile_cfg = data.get(profile, {}) if profile else {}
    if profile_cfg and not isinstance(profile_cfg, dict):
        raise ValueError(f"Expected {profile!r} in {path} to be a mapping")
    merged = dict(data)
    if profile:
        merged.pop(profile, None)
        merged.update(profile_cfg)
    return merged
