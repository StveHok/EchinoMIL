"""Shared reproducibility, device, serialization, and label utilities."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


LABEL_TO_INT = {"AE": 0, "CE": 1}
INT_TO_LABEL = {0: "AE", 1: "CE"}


def seed_everything(seed: int = 44, deterministic: bool = True) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible runs."""
    seed = int(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)


def configure_strict_fp32(disable_tf32: bool = True) -> None:
    """Configure strict FP32 execution (optionally disabling TF32 on Ampere+ GPUs)."""
    allow_tf32 = not bool(disable_tf32)
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = allow_tf32
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest" if disable_tf32 else "high")


def get_device(device: str | torch.device | None = None) -> torch.device:
    """Resolve a PyTorch device string or auto-select CUDA when available."""
    if isinstance(device, torch.device):
        return device
    if device is None or str(device).strip().lower() in {"", "auto"}:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resolved = torch.device(str(device).strip())
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device was requested but CUDA is not available.")
    return resolved


def ensure_dir(path: str | os.PathLike[str]) -> Path:
    """Create directory (and parents) if missing and return its Path."""
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    return target


def _json_sanitize(value: Any) -> Any:
    """Recursively convert NumPy/Path objects into strict JSON-serializable types."""
    if isinstance(value, dict):
        return {str(k): _json_sanitize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_sanitize(v) for v in value]
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, np.ndarray):
        return _json_sanitize(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        val = float(value)
        return val if np.isfinite(val) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def save_json(path: str | os.PathLike[str], payload: Any, *, indent: int = 2) -> Path:
    """Write a JSON file in UTF-8 without BOM, converting NumPy/Path values cleanly."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_json_sanitize(payload), indent=indent, allow_nan=False) + "\n"
    target.write_text(text, encoding="utf-8")
    return target


def load_json(path: str | os.PathLike[str]) -> Any:
    """Read a JSON file from disk."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_yaml(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read a YAML configuration file and return a dictionary."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return {} if data is None else dict(data)


def parse_label(value: Any) -> int:
    """Convert AE/CE string or 0/1 integer into canonical binary label (AE=0, CE=1)."""
    if isinstance(value, (int, np.integer)) and int(value) in (0, 1):
        return int(value)
    text = str(value).strip().upper()
    if text in {"0", "AE"}:
        return 0
    if text in {"1", "CE"}:
        return 1
    raise ValueError(f"Unsupported echinococcosis class label: {value!r} (expected AE/0 or CE/1)")


def label_to_name(label: int) -> str:
    """Convert canonical binary integer label (0/1) to 'AE' or 'CE'."""
    int_label = int(label)
    if int_label not in INT_TO_LABEL:
        raise ValueError(f"Unsupported integer label: {label!r} (expected 0 or 1)")
    return INT_TO_LABEL[int_label]
