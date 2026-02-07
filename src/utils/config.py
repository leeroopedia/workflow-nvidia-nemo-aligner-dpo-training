"""
Configuration loading and management.

Handles YAML configuration files with support for CLI overrides,
nested parameter access, and validation of required fields.
"""

import logging
from pathlib import Path
from typing import Any, Optional

import yaml
from omegaconf import DictConfig, OmegaConf

logger = logging.getLogger(__name__)


def load_config(config_path: str) -> DictConfig:
    """Load a YAML configuration file into an OmegaConf DictConfig.

    Supports the ``defaults`` key for inheriting from a base config.

    Args:
        config_path: Path to the YAML config file.

    Returns:
        Resolved OmegaConf DictConfig.

    Raises:
        FileNotFoundError: If the config file does not exist.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path, "r", encoding="utf-8") as f:
        raw_config = yaml.safe_load(f)

    if raw_config is None:
        raw_config = {}

    # Handle defaults inheritance
    if "defaults" in raw_config:
        defaults = raw_config.pop("defaults")
        base_configs = []
        for default in defaults:
            if isinstance(default, str):
                base_path = path.parent / f"{default}.yaml"
                if base_path.exists():
                    base_configs.append(load_config(str(base_path)))
                else:
                    logger.warning("Default config not found: %s", base_path)

        # Merge: base configs first, then current config overrides
        merged = OmegaConf.create({})
        for base in base_configs:
            merged = OmegaConf.merge(merged, base)
        merged = OmegaConf.merge(merged, OmegaConf.create(raw_config))
        return merged

    return OmegaConf.create(raw_config)


def merge_cli_args(
    config: DictConfig, overrides: list[str]
) -> DictConfig:
    """Merge CLI argument overrides into the configuration.

    Supports dot-notation for nested keys:
        ``model.dpo.ref_policy_kl_penalty=0.5``

    Args:
        config: Base configuration.
        overrides: List of ``key=value`` strings.

    Returns:
        Updated configuration.
    """
    override_dict = {}
    for override in overrides:
        if "=" not in override:
            logger.warning("Skipping malformed override: %s", override)
            continue

        key, value = override.split("=", 1)
        # Try to parse value as appropriate type
        value = _parse_value(value)
        _set_nested(override_dict, key.strip(), value)

    override_cfg = OmegaConf.create(override_dict)
    return OmegaConf.merge(config, override_cfg)


def validate_config(config: DictConfig) -> list[str]:
    """Validate that required configuration fields are set.

    Args:
        config: Configuration to validate.

    Returns:
        List of error messages for missing/invalid fields.
    """
    errors = []

    # Required fields
    required = [
        "model.restore_from_path",
        "model.data.train_ds.file_path",
    ]

    for field in required:
        try:
            val = OmegaConf.select(config, field)
            if val is None:
                errors.append(f"Required field '{field}' is not set.")
        except Exception:
            errors.append(f"Required field '{field}' is missing.")

    # Validate DPO parameters
    try:
        beta = OmegaConf.select(config, "model.dpo.ref_policy_kl_penalty")
        if beta is not None and (beta <= 0 or beta > 10):
            errors.append(
                f"model.dpo.ref_policy_kl_penalty={beta} is outside "
                f"recommended range (0, 10]."
            )
    except Exception:
        pass

    return errors


def _parse_value(value: str) -> Any:
    """Try to parse a string value into its appropriate Python type."""
    if value.lower() in ("true", "yes"):
        return True
    if value.lower() in ("false", "no"):
        return False
    if value.lower() in ("null", "none", "~"):
        return None
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        pass
    return value


def _set_nested(d: dict, key: str, value: Any) -> None:
    """Set a nested dictionary value using dot-notation key."""
    keys = key.split(".")
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = value
