"""Configuration loading utilities."""

import yaml
from pathlib import Path
from typing import Dict, Any


def load_config(path: str | Path) -> Dict[str, Any]:
    """
    Load configuration from YAML file.

    Args:
        path: Path to YAML configuration file

    Returns:
        Dictionary containing configuration data
    """
    path = Path(path)
    with open(path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config or {}