"""Checkpoint saving/loading with strict compatibility for new and reference weights."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn

from echinomil.models.aggregators import build_aggregator, canonical_aggregator_name
from echinomil.models.encoders import EchinoEncoder, build_encoder


_SENSITIVE_META_SUBSTRINGS = (
    "path",
    "dir",
    "csv",
    "root",
    "cache",
    "weight",
    "manifest",
    "split",
    "sha256",
)


@dataclass
class FoldModel:
    """Loaded single-fold EchinoMIL encoder, aggregator, and calibration temperature."""

    fold_id: int
    encoder: EchinoEncoder
    aggregator: nn.Module
    temperature: float = 1.0
    backbone_name: str = "swin_t"
    input_size: int = 224
    aggregator_method: str = "gated_attention"
    metadata: dict[str, Any] = field(default_factory=dict)


def _sanitize_metadata(metadata: Mapping[str, Any] | None) -> dict[str, Any]:
    """Strip local path-like keys and non-primitive payloads from saved metadata."""
    if not metadata:
        return {}
    clean: dict[str, Any] = {}
    for key, value in metadata.items():
        k_lower = str(key).lower()
        if any(tok in k_lower for tok in _SENSITIVE_META_SUBSTRINGS):
            continue
        if isinstance(value, (str, int, float, bool)) or value is None:
            if isinstance(value, str) and (":\\" in value or ":/" in value):
                continue
            clean[str(key)] = value
        elif isinstance(value, (list, tuple)) and all(isinstance(v, (int, float, str, bool)) for v in value):
            clean[str(key)] = list(value)
    return clean


def save_clean_checkpoint(
    path: str | Path,
    model: nn.Module,
    *,
    metadata: Mapping[str, Any] | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    inference_only: bool = True,
) -> Path:
    """Save a portable model checkpoint with zero local paths or unneeded optimizer state.

    For ``EchinoEncoder``, saves canonical torchvision ``backbone.state_dict()`` keys so
    checkpoints remain strictly compatible across loaders.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(model, EchinoEncoder):
        raw_sd = model.backbone.state_dict()
        inferred_meta: dict[str, Any] = {
            "backbone": model.backbone_name,
            "input_size": model.input_size,
            "dropout": model.dropout,
            "num_classes": model.num_classes,
            "embed_dim": model.embed_dim,
        }
    else:
        raw_sd = model.state_dict()
        inferred_meta = {}
        for attr in (
            "input_dim",
            "hidden_dim",
            "attn_dim",
            "dropout",
            "num_classes",
            "n_heads",
            "n_inducing",
            "n_isab",
            "n_seeds",
            "d_state",
            "d_conv",
            "expand",
            "n_layers",
            "order_by_prob",
        ):
            if hasattr(model, attr):
                inferred_meta[attr] = getattr(model, attr)

    cpu_state_dict = {k: v.detach().cpu() for k, v in raw_sd.items()}
    merged_meta = {**inferred_meta, **_sanitize_metadata(metadata)}

    payload: dict[str, Any] = {
        "schema_version": 1,
        "model_state_dict": cpu_state_dict,
        "metadata": merged_meta,
    }
    for top_key in ("fold_id", "epoch", "best_epoch", "val_auc", "best_val_auc", "aggregator_method", "input_dim"):
        if metadata and top_key in metadata:
            payload[top_key] = metadata[top_key]

    if not inference_only and optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()

    torch.save(payload, target)
    return target


def _extract_state_dict(checkpoint: Any) -> dict[str, torch.Tensor]:
    if isinstance(checkpoint, Mapping):
        if "model_state_dict" in checkpoint:
            return dict(checkpoint["model_state_dict"])
        if "state_dict" in checkpoint:
            return dict(checkpoint["state_dict"])
        if all(isinstance(v, torch.Tensor) for v in checkpoint.values()):
            return dict(checkpoint)
    raise ValueError("Checkpoint does not contain a valid model_state_dict.")


def _strip_prefix(state_dict: Mapping[str, torch.Tensor], prefix: str) -> dict[str, torch.Tensor]:
    if state_dict and all(k.startswith(prefix) for k in state_dict):
        return {k[len(prefix) :]: v for k, v in state_dict.items()}
    return dict(state_dict)


def _infer_backbone_from_state_dict(state_dict: Mapping[str, torch.Tensor]) -> str:
    keys = set(state_dict.keys())
    if "norm.weight" in keys and any(k.startswith("head.") for k in keys):
        return "swin_t"
    if any(k.startswith("classifier.") for k in keys):
        return "efficientnet_b2"
    raise ValueError("Unable to infer encoder backbone from checkpoint keys; pass backbone_name explicitly.")


def load_encoder_checkpoint(
    checkpoint_path: str | Path,
    *,
    device: str | torch.device = "cpu",
    backbone_name: str | None = None,
    dropout: float | None = None,
    eval_mode: bool = True,
    freeze: bool = True,
) -> tuple[EchinoEncoder, dict[str, Any]]:
    """Load an EchinoEncoder checkpoint strictly (``strict=True``) from new or legacy formats."""
    dev = torch.device(device)
    ckpt = torch.load(Path(checkpoint_path), map_location=dev, weights_only=False)
    state_dict = _extract_state_dict(ckpt)
    state_dict = _strip_prefix(state_dict, "module.")
    state_dict = _strip_prefix(state_dict, "backbone.")

    meta = dict(ckpt.get("metadata", {})) if isinstance(ckpt, Mapping) else {}
    legacy_args = dict(ckpt.get("args", {})) if isinstance(ckpt, Mapping) else {}

    resolved_backbone = (
        backbone_name
        or meta.get("backbone")
        or legacy_args.get("backbone")
        or _infer_backbone_from_state_dict(state_dict)
    )
    resolved_dropout = dropout
    if resolved_dropout is None:
        raw_do = meta.get("dropout", legacy_args.get("dropout"))
        resolved_dropout = float(raw_do) if raw_do is not None else None

    encoder = build_encoder(
        backbone_name=str(resolved_backbone),
        num_classes=int(meta.get("num_classes", 2)),
        dropout=resolved_dropout,
        pretrained=False,
    )
    encoder.backbone.load_state_dict(state_dict, strict=True)
    encoder.to(dev)
    if eval_mode:
        encoder.eval()
    if freeze:
        for param in encoder.parameters():
            param.requires_grad = False

    input_size = int(meta.get("input_size", legacy_args.get("input_size", encoder.input_size)))
    encoder.input_size = input_size
    clean_meta = {
        "backbone": encoder.backbone_name,
        "input_size": input_size,
        "dropout": encoder.dropout,
        "embed_dim": encoder.embed_dim,
        "feature_dim": encoder.feature_dim,
        "fold_id": int(ckpt.get("fold_id", meta.get("fold_id", -1))) if isinstance(ckpt, Mapping) else -1,
        "epoch": int(ckpt.get("epoch", meta.get("epoch", -1))) if isinstance(ckpt, Mapping) else -1,
        "val_auc": ckpt.get("val_auc", meta.get("val_auc")) if isinstance(ckpt, Mapping) else None,
    }
    return encoder, clean_meta


def _infer_aggregator_from_state_dict(state_dict: Mapping[str, torch.Tensor]) -> str:
    keys = set(state_dict.keys())
    if any(k.startswith("isab_layers.") or k.startswith("pma.") for k in keys):
        return "set_transformer"
    if any(k.startswith("mamba_layers.") for k in keys):
        return "mamba_style"
    if "attn_v.0.weight" in keys and "attn_u.0.weight" in keys and "attn_w.weight" in keys:
        return "gated_attention"
    if "instance.0.weight" in keys and "classifier.1.weight" in keys:
        return "feature_mean"
    return "probability_mean"


def load_aggregator_checkpoint(
    checkpoint_path: str | Path,
    *,
    device: str | torch.device = "cpu",
    method: str | None = None,
    eval_mode: bool = True,
    freeze: bool = True,
) -> tuple[nn.Module, dict[str, Any]]:
    """Load a Stage-2 MIL aggregator checkpoint strictly (``strict=True``) from new or legacy formats."""
    dev = torch.device(device)
    ckpt = torch.load(Path(checkpoint_path), map_location=dev, weights_only=False)
    state_dict = _extract_state_dict(ckpt)
    state_dict = _strip_prefix(state_dict, "module.")

    meta = dict(ckpt.get("metadata", {})) if isinstance(ckpt, Mapping) else {}
    legacy_args = dict(ckpt.get("args", {})) if isinstance(ckpt, Mapping) else {}

    raw_method = (
        method
        or (ckpt.get("aggregator_method") if isinstance(ckpt, Mapping) else None)
        or meta.get("aggregator_method")
        or legacy_args.get("aggregator_method")
        or _infer_aggregator_from_state_dict(state_dict)
    )
    if str(raw_method).strip().lower() == "auto":
        raw_method = _infer_aggregator_from_state_dict(state_dict)
    canonical_method = canonical_aggregator_name(str(raw_method))

    input_dim = (
        (ckpt.get("input_dim") if isinstance(ckpt, Mapping) else None)
        or meta.get("input_dim")
        or (int(state_dict["instance.0.weight"].shape[1]) if "instance.0.weight" in state_dict else 769)
    )
    hidden_dim = (
        meta.get("hidden_dim")
        or legacy_args.get("hidden_dim")
        or (int(state_dict["instance.0.weight"].shape[0]) if "instance.0.weight" in state_dict else 256)
    )
    attn_dim = (
        meta.get("attn_dim")
        or legacy_args.get("attn_dim")
        or (int(state_dict["attn_w.weight"].shape[1]) if "attn_w.weight" in state_dict else 128)
    )
    dropout = float(meta.get("dropout", legacy_args.get("dropout", 0.25)))

    build_kwargs: dict[str, Any] = {
        "hidden_dim": int(hidden_dim),
        "attn_dim": int(attn_dim),
        "dropout": dropout,
        "num_classes": int(meta.get("num_classes", 2)),
    }
    for extra_key in ("n_heads", "n_inducing", "n_isab", "n_seeds", "d_state", "d_conv", "expand", "n_layers", "order_by_prob"):
        if extra_key in meta:
            build_kwargs[extra_key] = meta[extra_key]
        elif extra_key in legacy_args:
            build_kwargs[extra_key] = legacy_args[extra_key]

    model = build_aggregator(canonical_method, input_dim=int(input_dim), **build_kwargs)
    if canonical_method != "probability_mean":
        model.load_state_dict(state_dict, strict=True)
    model.to(dev)
    if eval_mode:
        model.eval()
    if freeze:
        for param in model.parameters():
            param.requires_grad = False

    clean_meta = {
        "aggregator_method": canonical_method,
        "input_dim": int(input_dim),
        "hidden_dim": int(hidden_dim),
        "attn_dim": int(attn_dim),
        "dropout": dropout,
        "fold_id": int(ckpt.get("fold_id", meta.get("fold_id", -1))) if isinstance(ckpt, Mapping) else -1,
        "best_epoch": int(ckpt.get("best_epoch", meta.get("best_epoch", -1))) if isinstance(ckpt, Mapping) else -1,
        "best_val_auc": ckpt.get("best_val_auc", meta.get("best_val_auc")) if isinstance(ckpt, Mapping) else None,
    }
    return model, clean_meta


def load_temperatures(
    temperatures_source: str | Path | Sequence[float] | Mapping[str | int, float] | None,
    *,
    folds: Sequence[int] | None = None,
    num_folds: int = 5,
) -> dict[int, float]:
    """Load and validate positive scalar calibration temperatures keyed by fold ID."""
    target_folds = list(range(num_folds)) if folds is None else [int(f) for f in folds]
    if temperatures_source is None:
        return {f: 1.0 for f in target_folds}

    if isinstance(temperatures_source, (str, Path)):
        payload = json.loads(Path(temperatures_source).read_text(encoding="utf-8"))
        if isinstance(payload, Mapping):
            if "folds" in payload and isinstance(payload["folds"], Mapping):
                parsed = {int(k): float(v) for k, v in payload["folds"].items()}
            elif "temperatures" in payload and isinstance(payload["temperatures"], Sequence):
                parsed = {idx: float(v) for idx, v in enumerate(payload["temperatures"])}
            else:
                parsed = {int(k): float(v) for k, v in payload.items()}
        elif isinstance(payload, list):
            if payload and isinstance(payload[0], Mapping) and "fold_id" in payload[0]:
                parsed = {}
                for row in payload:
                    fid = int(row["fold_id"])
                    t_val = float(row["temperature"])
                    if fid in parsed and not math.isclose(parsed[fid], t_val, rel_tol=0.0, abs_tol=1e-9):
                        raise ValueError(f"Conflicting temperatures for fold {fid}")
                    parsed[fid] = t_val
            else:
                parsed = {idx: float(v) for idx, v in enumerate(payload)}
        else:
            raise ValueError(f"Unsupported temperatures JSON schema in {temperatures_source}")
    elif isinstance(temperatures_source, Mapping):
        parsed = {int(k): float(v) for k, v in temperatures_source.items()}
    else:
        seq = [float(v) for v in temperatures_source]
        if len(seq) == len(target_folds):
            parsed = {fid: seq[i] for i, fid in enumerate(target_folds)}
        else:
            parsed = {idx: val for idx, val in enumerate(seq)}

    result: dict[int, float] = {}
    for fid in target_folds:
        if fid not in parsed:
            raise KeyError(f"Missing calibration temperature for fold {fid}")
        t_val = float(parsed[fid])
        if not math.isfinite(t_val) or t_val <= 0.0:
            raise ValueError(f"Temperature for fold {fid} must be finite and positive, got {t_val}")
        result[fid] = t_val
    return result


def _resolve_fold_checkpoint(base_dir: Path, fold_id: int, candidates: Sequence[str]) -> Path:
    for rel in candidates:
        path = base_dir / rel.format(fold=fold_id)
        if path.is_file():
            return path
    tried = [str(base_dir / rel.format(fold=fold_id)) for rel in candidates]
    raise FileNotFoundError(f"Could not find checkpoint for fold {fold_id}. Tried: {tried}")


def _discover_fold_ids(base_dir: Path, kind: str) -> list[int]:
    found: set[int] = set()
    if base_dir.is_dir():
        for entry in base_dir.iterdir():
            name = entry.name
            if entry.is_dir() and name.startswith("fold_"):
                suffix = name.split("_", 1)[1]
                if suffix.isdigit():
                    found.add(int(suffix))
            elif entry.is_file() and name.startswith("fold_") and name.endswith(".pth"):
                parts = name.split("_")
                if len(parts) >= 2 and parts[1].isdigit():
                    found.add(int(parts[1]))
    if not found:
        raise FileNotFoundError(f"No fold checkpoints discovered in {kind} directory: {base_dir}")
    return sorted(found)


def load_fold_models(
    encoder_source: str | Path | Sequence[str | Path] | Mapping[int, str | Path],
    aggregator_source: str | Path | Sequence[str | Path] | Mapping[int, str | Path],
    *,
    temperatures: str | Path | Sequence[float] | Mapping[str | int, float] | None = None,
    folds: Sequence[int] | None = None,
    device: str | torch.device = "cpu",
    backbone_name: str | None = None,
    aggregator_method: str | None = None,
) -> list[FoldModel]:
    """Load matched single- or multi-fold encoder + aggregator pairs with optional temperatures.

    Accepts either checkpoint directories (supporting nested ``fold_{k}/best_model.pth`` and
    ``fold_{k}/fold_{k}_best_aggregator.pth`` as well as flat ``fold_{k}_*.pth`` layouts),
    explicit path sequences, or ``{fold_id: path}`` mappings.
    """
    encoder_patterns = (
        "fold_{fold}/best_model.pth",
        "fold_{fold}/encoder.pth",
        "fold_{fold}_best_model.pth",
        "fold_{fold}_encoder.pth",
    )
    aggregator_patterns = (
        "fold_{fold}/fold_{fold}_best_aggregator.pth",
        "fold_{fold}/best_aggregator.pth",
        "fold_{fold}/aggregator.pth",
        "fold_{fold}_best_aggregator.pth",
        "fold_{fold}_aggregator.pth",
    )

    if isinstance(encoder_source, (str, Path)):
        enc_path_obj = Path(encoder_source)
        if enc_path_obj.is_file():
            fold_ids = [0] if folds is None else [int(f) for f in folds]
            enc_map = {fold_ids[0]: enc_path_obj}
        else:
            fold_ids = _discover_fold_ids(enc_path_obj, "encoder") if folds is None else [int(f) for f in folds]
            enc_map = {fid: _resolve_fold_checkpoint(enc_path_obj, fid, encoder_patterns) for fid in fold_ids}
    elif isinstance(encoder_source, Mapping):
        fold_ids = sorted(int(k) for k in encoder_source) if folds is None else [int(f) for f in folds]
        enc_map = {fid: Path(encoder_source[fid]) for fid in fold_ids}
    else:
        seq = [Path(p) for p in encoder_source]
        fold_ids = list(range(len(seq))) if folds is None else [int(f) for f in folds]
        enc_map = {fid: seq[i] for i, fid in enumerate(fold_ids)}

    if isinstance(aggregator_source, (str, Path)):
        agg_path_obj = Path(aggregator_source)
        if agg_path_obj.is_file():
            agg_map = {fold_ids[0]: agg_path_obj}
        else:
            agg_map = {fid: _resolve_fold_checkpoint(agg_path_obj, fid, aggregator_patterns) for fid in fold_ids}
    elif isinstance(aggregator_source, Mapping):
        agg_map = {fid: Path(aggregator_source[fid]) for fid in fold_ids}
    else:
        seq = [Path(p) for p in aggregator_source]
        agg_map = {fid: seq[i] for i, fid in enumerate(fold_ids)}

    temp_map = load_temperatures(temperatures, folds=fold_ids, num_folds=len(fold_ids))

    models_out: list[FoldModel] = []
    for fid in fold_ids:
        encoder, enc_meta = load_encoder_checkpoint(
            enc_map[fid],
            device=device,
            backbone_name=backbone_name,
            eval_mode=True,
            freeze=True,
        )
        aggregator, agg_meta = load_aggregator_checkpoint(
            agg_map[fid],
            device=device,
            method=aggregator_method,
            eval_mode=True,
            freeze=True,
        )
        if enc_meta["fold_id"] >= 0 and agg_meta["fold_id"] >= 0 and enc_meta["fold_id"] != agg_meta["fold_id"]:
            raise ValueError(
                f"Fold mismatch between encoder ({enc_meta['fold_id']}) and aggregator ({agg_meta['fold_id']})."
            )
        models_out.append(
            FoldModel(
                fold_id=fid,
                encoder=encoder,
                aggregator=aggregator,
                temperature=temp_map[fid],
                backbone_name=enc_meta["backbone"],
                input_size=enc_meta["input_size"],
                aggregator_method=agg_meta["aggregator_method"],
                metadata={"encoder": enc_meta, "aggregator": agg_meta},
            )
        )
    return models_out
