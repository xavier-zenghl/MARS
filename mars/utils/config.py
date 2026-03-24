import argparse
import copy

import yaml


def _deep_merge(base, override):
    """Recursively merge override into base dict."""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _cast_override_value(value):
    """Cast CLI override strings to primitive Python types when possible."""
    lowered = value.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if lowered in {"null", "none"}:
        return None

    for caster in (int, float):
        try:
            return caster(value)
        except ValueError:
            pass
    return value


def _apply_overrides(cfg, overrides):
    """Apply dot-notation overrides like 'model.d_model=512'."""
    for override in overrides:
        key, value = override.split("=", 1)
        keys = key.split(".")
        target = cfg
        for part in keys[:-1]:
            if part not in target or not isinstance(target[part], dict):
                target[part] = {}
            target = target[part]
        target[keys[-1]] = _cast_override_value(value)
    return cfg


def load_config(config_path, default_path="configs/default.yaml", overrides=None):
    """Load YAML config with optional default merging and CLI overrides."""
    with open(default_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if config_path != default_path:
        with open(config_path, "r", encoding="utf-8") as f:
            override_cfg = yaml.safe_load(f)
        if override_cfg:
            cfg = _deep_merge(cfg, override_cfg)

    if overrides:
        cfg = _apply_overrides(cfg, overrides)

    return cfg


def parse_args_with_config():
    """Parse CLI args: --config <path> plus any dot-notation overrides."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument(
        "overrides",
        nargs="*",
        help="Override config values, e.g. model.d_model=512",
    )
    args = parser.parse_args()
    return load_config(args.config, overrides=args.overrides)
