"""Stage-2 patient-level MIL aggregator training and inner-val temperature fitting.

Supports all EchinoMIL patient-level aggregators on frozen Stage-1 features:
- ``gated_attention`` (alias ``vanilla_attention``): primary 769->256->128 gated attention MIL
- ``feature_mean`` (alias ``embedding_mean``): uniform feature-space mean pooling
- ``probability_mean`` (alias ``prob_mean``): untrained arithmetic mean of image CE probabilities
- ``set_transformer``: permutation-invariant Set Transformer (ISAB + PMA)
- ``mamba_style`` (alias ``mamba_mil``): causal selective SSM ordered by image CE probability

Each fold trains with one full patient bag per step, inverse-frequency
class-weighted cross-entropy, AdamW, inner-validation patient AUROC early
stopping, and fold-local LBFGS scalar temperature scaling on inner-validation
patient logits (never touching outer-test labels).
"""

from __future__ import annotations

import csv
import math
import random
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from echinomil.calibration.temperature import (
    DEFAULT_THRESHOLD,
    calibrate_fold_logits,
    save_temperatures,
    softmax_with_temperature,
)
from echinomil.models.aggregators import build_aggregator, canonical_aggregator_name
from echinomil.models.checkpoint import load_aggregator_checkpoint, save_clean_checkpoint
from echinomil.utils import ensure_dir, get_device, save_json, seed_everything


@dataclass
class Stage2Config:
    """Hyperparameters for Stage-2 patient MIL aggregator cross-validation."""

    aggregator: str = "gated_attention"
    include_image_prob: bool = True
    hidden_dim: int = 256
    attn_dim: int = 128
    dropout: float = 0.25
    epochs: int = 300
    patience: int = 40
    lr: float = 1.0e-3
    weight_decay: float = 1.0e-4
    scheduler: str = "none"  # "none" for gated_attention/feature_mean; "cosine" for set_transformer/mamba_style
    ordering: str = "auto"  # "auto" -> image_ce_prob_ascending for mamba_style, else "none"
    # Optional Set Transformer & Mamba-style hyperparameters
    n_heads: int = 4
    n_inducing: int = 8
    n_isab: int = 1
    n_seeds: int = 1
    d_state: int = 16
    d_conv: int = 4
    expand: int = 2
    n_layers: int = 1
    fit_temperature: bool = True
    seed: int = 44
    device: str = "auto"
    threshold: float = DEFAULT_THRESHOLD
    extra_kwargs: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any], aggregator_override: Optional[str] = None) -> "Stage2Config":
        """Build Stage2Config from YAML dict (supports 'stage2' or 'aggregators.<name>')."""
        merged: Dict[str, Any] = {}
        for top_key in ("seed", "threshold", "include_image_prob"):
            if top_key in payload:
                merged[top_key] = payload[top_key]

        if aggregator_override and "aggregators" in payload and isinstance(payload["aggregators"], Mapping):
            agg_map = payload["aggregators"]
            block = agg_map.get(aggregator_override)
            if block is None and aggregator_override == "probability_mean":
                block = agg_map.get("prob_mean")
            if isinstance(block, Mapping):
                merged.update(block)
                if "method" in block:
                    merged["aggregator"] = block["method"]
            merged["aggregator"] = aggregator_override
        elif "stage2" in payload and isinstance(payload["stage2"], Mapping):
            merged.update(payload["stage2"])
        else:
            merged.update(payload)

        if "method" in merged and "aggregator" not in merged:
            merged["aggregator"] = merged["method"]
        if "d_model" in merged and "hidden_dim" not in merged:
            merged["hidden_dim"] = merged["d_model"]

        valid = cls.__dataclass_fields__.keys()
        filtered = {k: v for k, v in merged.items() if k in valid}
        if aggregator_override:
            filtered["aggregator"] = aggregator_override
        return cls(**filtered)


def _binary_auroc(labels: Sequence[int], probs: Sequence[float]) -> float:
    y = np.asarray(labels, dtype=np.int64)
    p = np.nan_to_num(np.asarray(probs, dtype=np.float64), nan=0.5, posinf=1.0, neginf=0.0)
    pos = int((y == 1).sum())
    neg = int((y == 0).sum())
    if pos == 0 or neg == 0:
        return 0.5
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p), dtype=np.float64)
    i = 0
    while i < len(p):
        j = i
        while j + 1 < len(p) and p[order[j + 1]] == p[order[i]]:
            j += 1
        avg_rank = (i + j + 2) / 2.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    rank_sum_pos = float(ranks[y == 1].sum())
    return float((rank_sum_pos - pos * (pos + 1) / 2.0) / (pos * neg))


def _binary_metrics(
    labels: Sequence[int],
    probs: Sequence[float],
    threshold: float = DEFAULT_THRESHOLD,
) -> Dict[str, float]:
    y = np.asarray(labels, dtype=np.int64)
    p = np.nan_to_num(np.asarray(probs, dtype=np.float64), nan=0.5, posinf=1.0, neginf=0.0)
    pred = (p >= float(threshold)).astype(np.int64)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    sensitivity = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    npv = tn / (tn + fn) if (tn + fn) else 0.0
    f1 = 2.0 * precision * sensitivity / (precision + sensitivity) if (precision + sensitivity) else 0.0
    accuracy = (tp + tn) / max(len(y), 1)
    clipped = np.clip(p, 1e-7, 1.0 - 1e-7)
    nll = float(-np.mean(y * np.log(clipped) + (1.0 - y) * np.log(1.0 - clipped))) if len(y) else 0.0
    brier = float(np.mean((p - y) ** 2)) if len(y) else 0.0
    return {
        "auroc": _binary_auroc(y, p),
        "accuracy": float(accuracy),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "precision": float(precision),
        "npv": float(npv),
        "f1": float(f1),
        "brier": brier,
        "nll": nll,
        "threshold": float(threshold),
    }


def load_feature_bags(
    npz_path: Union[str, Path],
    *,
    include_image_prob: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Load Stage-1 feature NPZ and group instances into patient bags.

    Validates that no patient crosses class labels or train/val/test splits.
    """
    with np.load(Path(npz_path), allow_pickle=True) as data:
        emb = np.asarray(data["embeddings"], dtype=np.float32)
        ce_probs = np.asarray(data["ce_probs"], dtype=np.float32)
        labels = np.asarray(data["labels"], dtype=np.int64)
        splits = [str(v) for v in data["splits"]]
        if "patient_ids" in data.files:
            patient_ids = [str(v) for v in data["patient_ids"]]
        elif "group_ids" in data.files:
            patient_ids = [str(v) for v in data["group_ids"]]
        else:
            raise KeyError("Feature NPZ must contain 'patient_ids' or 'group_ids'.")
        image_paths = (
            [str(v) for v in data["image_paths"]]
            if "image_paths" in data.files
            else [""] * len(patient_ids)
        )
        image_keys = (
            [str(v) for v in data["image_keys"]]
            if "image_keys" in data.files
            else [Path(p).name if p else f"img_{i:04d}" for i, p in enumerate(image_paths)]
        )

    x_all = (
        np.concatenate([emb, ce_probs[:, None]], axis=1).astype(np.float32)
        if include_image_prob
        else emb.astype(np.float32)
    )

    grouped: Dict[str, Dict[str, Any]] = {}
    for idx, pid in enumerate(patient_ids):
        if pid not in grouped:
            grouped[pid] = {
                "patient_id": pid,
                "label": int(labels[idx]),
                "split": splits[idx],
                "x": [],
                "probs": [],
                "image_paths": [],
                "image_keys": [],
            }
        bag = grouped[pid]
        if bag["label"] != int(labels[idx]) or bag["split"] != splits[idx]:
            raise ValueError(f"Patient {pid!r} crosses class labels or splits in {npz_path}.")
        bag["x"].append(x_all[idx])
        bag["probs"].append(float(ce_probs[idx]))
        bag["image_paths"].append(image_paths[idx])
        bag["image_keys"].append(image_keys[idx])

    bags: List[Dict[str, Any]] = []
    for pid in sorted(grouped):
        item = grouped[pid]
        bags.append(
            {
                "patient_id": pid,
                "label": item["label"],
                "split": item["split"],
                "x": np.stack(item["x"], axis=0).astype(np.float32),
                "probs": np.asarray(item["probs"], dtype=np.float32),
                "image_paths": item["image_paths"],
                "image_keys": item["image_keys"],
            }
        )

    meta = {
        "n_bags": len(bags),
        "n_images": int(len(labels)),
        "embedding_dim": int(emb.shape[1]),
        "input_dim": int(x_all.shape[1]),
        "include_image_prob": bool(include_image_prob),
    }
    return bags, meta


def order_bag_frames(
    bag: Mapping[str, Any],
    ordering: str = "none",
    rng: Optional[np.random.Generator] = None,
) -> Dict[str, Any]:
    """Reorder frames within a patient bag according to a deterministic or random rule."""
    n = len(bag["probs"])
    if n <= 1 or ordering in {"none", ""}:
        return dict(bag)

    mode = str(ordering).strip().lower()
    if mode in {"image_ce_prob_ascending", "lesion_confidence", "ce_prob"}:
        idx = np.argsort(bag["probs"], kind="mergesort")
    elif mode == "entropy":
        p = np.clip(np.asarray(bag["probs"], dtype=np.float64), 1e-7, 1.0 - 1e-7)
        ent = -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))
        idx = np.argsort(ent, kind="mergesort")
    elif mode == "random":
        gen = rng if rng is not None else np.random.default_rng()
        idx = gen.permutation(n)
    else:
        raise ValueError(f"Unsupported bag ordering strategy: {ordering!r}")

    reordered = dict(bag)
    reordered["x"] = bag["x"][idx]
    reordered["probs"] = bag["probs"][idx]
    reordered["image_paths"] = [bag["image_paths"][i] for i in idx]
    reordered["image_keys"] = [bag["image_keys"][i] for i in idx]
    return reordered


def _resolve_ordering(config: Stage2Config, method: str) -> str:
    if config.ordering == "auto":
        return "image_ce_prob_ascending" if method == "mamba_style" else "none"
    return config.ordering


def _build_stage2_model(method: str, input_dim: int, config: Stage2Config, ordering: str) -> nn.Module:
    kwargs: Dict[str, Any] = {
        "hidden_dim": int(config.hidden_dim),
        "attn_dim": int(config.attn_dim),
        "dropout": float(config.dropout),
    }
    if method == "set_transformer":
        kwargs.update(
            {
                "n_heads": int(config.n_heads),
                "n_inducing": int(config.n_inducing),
                "n_isab": int(config.n_isab),
                "n_seeds": int(config.n_seeds),
            }
        )
    elif method == "mamba_style":
        # MambaStyleMIL sorts internally when order_by_prob=True; disable only if caller wants custom ordering.
        internal_sort = ordering in {"image_ce_prob_ascending", "lesion_confidence", "ce_prob"}
        kwargs.update(
            {
                "d_state": int(config.d_state),
                "d_conv": int(config.d_conv),
                "expand": int(config.expand),
                "n_layers": int(config.n_layers),
                "order_by_prob": internal_sort,
            }
        )
    kwargs.update(config.extra_kwargs)
    return build_aggregator(method, input_dim=int(input_dim), **kwargs)


def _forward_aggregator(model: nn.Module, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Call an aggregator and normalize output to (logits [2,], weights [N,])."""
    out = model(x)
    if isinstance(out, tuple) and len(out) == 2:
        logits, weights = out
    else:
        logits = out
        weights = torch.full((x.shape[0],), 1.0 / max(x.shape[0], 1), dtype=x.dtype, device=x.device)
    if logits.ndim == 2 and logits.shape[0] == 1:
        logits = logits.squeeze(0)
    if weights is None:
        weights = torch.full((x.shape[0],), 1.0 / max(x.shape[0], 1), dtype=x.dtype, device=x.device)
    elif weights.ndim == 2 and weights.shape[0] == 1:
        weights = weights.squeeze(0)
    return logits, weights


@torch.inference_mode()
def _collect_split_outputs(
    model: nn.Module,
    bags: Sequence[Mapping[str, Any]],
    ordering: str,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, Any]], List[Dict[str, Any]]]:
    model.eval()
    logits_list: List[np.ndarray] = []
    labels_list: List[int] = []
    patient_records: List[Dict[str, Any]] = []
    instance_records: List[Dict[str, Any]] = []
    external_ordering = "none" if getattr(model, "order_by_prob", False) else ordering

    for bag in bags:
        ordered = order_bag_frames(bag, ordering=external_ordering)
        x = torch.from_numpy(ordered["x"]).to(device)
        logits, weights = _forward_aggregator(model, x)
        logits_np = logits.detach().float().cpu().numpy().astype(np.float64)
        weights_np = weights.detach().float().cpu().numpy().astype(np.float64)
        prob_raw = float(softmax_with_temperature(logits_np, temperature=1.0)[1])
        entropy = float(-np.sum(weights_np * np.log(np.clip(weights_np, 1e-12, 1.0))))
        norm_entropy = float(entropy / math.log(len(weights_np))) if len(weights_np) >= 2 else 0.0

        logits_list.append(logits_np)
        labels_list.append(int(ordered["label"]))
        patient_records.append(
            {
                "patient_id": ordered["patient_id"],
                "label": int(ordered["label"]),
                "split": ordered["split"],
                "n_images": int(len(weights_np)),
                "logit_ae": float(logits_np[0]),
                "logit_ce": float(logits_np[1]),
                "prob_ce_raw": prob_raw,
                "max_attention": float(np.max(weights_np)) if len(weights_np) else 0.0,
                "attention_entropy": norm_entropy,
            }
        )
        for img_idx, w in enumerate(weights_np):
            instance_records.append(
                {
                    "patient_id": ordered["patient_id"],
                    "label": int(ordered["label"]),
                    "split": ordered["split"],
                    "image_index": int(img_idx),
                    "image_key": ordered["image_keys"][img_idx],
                    "image_prob_ce": float(ordered["probs"][img_idx]),
                    "attention_weight": float(w),
                }
            )

    logits_arr = np.stack(logits_list, axis=0) if logits_list else np.zeros((0, 2), dtype=np.float64)
    labels_arr = np.asarray(labels_list, dtype=np.int64)
    return logits_arr, labels_arr, patient_records, instance_records


def _bag_class_weights(bags: Sequence[Mapping[str, Any]], device: torch.device) -> torch.Tensor:
    counts = Counter(int(b["label"]) for b in bags)
    n_ae = max(counts.get(0, 0), 1)
    n_ce = max(counts.get(1, 0), 1)
    total = float(n_ae + n_ce)
    return torch.tensor([n_ce / total, n_ae / total], dtype=torch.float32, device=device)


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def train_stage2_fold(
    npz_path: Union[str, Path],
    fold_id: int,
    output_dir: Union[str, Path],
    config: Stage2Config,
) -> Dict[str, Any]:
    """Train one outer fold of a Stage-2 patient MIL aggregator and fit inner-val T."""
    seed_everything(int(config.seed) + int(fold_id))
    device = get_device(config.device)
    method = canonical_aggregator_name(config.aggregator)
    ordering = _resolve_ordering(config, method)

    fold_dir = ensure_dir(Path(output_dir) / f"fold_{int(fold_id)}")
    bags, feature_meta = load_feature_bags(npz_path, include_image_prob=bool(config.include_image_prob))
    train_bags = [b for b in bags if b["split"] == "train"]
    val_bags = [b for b in bags if b["split"] == "val"]
    test_bags = [b for b in bags if b["split"] == "test"]
    if not train_bags or not val_bags:
        raise ValueError(f"Fold {fold_id} requires non-empty train and val patient bags.")

    input_dim = int(feature_meta["input_dim"])
    model = _build_stage2_model(method, input_dim=input_dim, config=config, ordering=ordering).to(device)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    is_trainable = len(trainable_params) > 0 and method != "probability_mean"
    external_ordering = "none" if getattr(model, "order_by_prob", False) else ordering

    ckpt_path = fold_dir / f"fold_{int(fold_id)}_best_aggregator.pth"
    best_val_auc = -1.0
    best_epoch = 0
    history: List[Dict[str, Any]] = []

    base_meta: Dict[str, Any] = {
        "stage": "stage2_aggregator",
        "fold_id": int(fold_id),
        "input_dim": input_dim,
        "aggregator_method": method,
        "hidden_dim": int(config.hidden_dim),
        "attn_dim": int(config.attn_dim),
        "dropout": float(config.dropout),
        "ordering": ordering,
        "seed": int(config.seed),
    }
    if method == "set_transformer":
        base_meta.update(
            {
                "n_heads": int(config.n_heads),
                "n_inducing": int(config.n_inducing),
                "n_isab": int(config.n_isab),
                "n_seeds": int(config.n_seeds),
            }
        )
    elif method == "mamba_style":
        base_meta.update(
            {
                "d_state": int(config.d_state),
                "d_conv": int(config.d_conv),
                "expand": int(config.expand),
                "n_layers": int(config.n_layers),
                "order_by_prob": bool(getattr(model, "order_by_prob", True)),
            }
        )

    if is_trainable:
        weights = _bag_class_weights(train_bags, device)
        criterion = nn.CrossEntropyLoss(weight=weights)
        optimizer = AdamW(trainable_params, lr=float(config.lr), weight_decay=float(config.weight_decay))
        use_cosine = (config.scheduler == "cosine") or (
            config.scheduler == "auto" and method in {"set_transformer", "mamba_style"}
        )
        scheduler = CosineAnnealingLR(optimizer, T_max=max(1, int(config.epochs))) if use_cosine else None

        patience_counter = 0
        rng = np.random.default_rng(int(config.seed) + int(fold_id))

        for epoch in range(1, int(config.epochs) + 1):
            random.shuffle(train_bags)
            model.train()
            running_loss = 0.0
            train_labels: List[int] = []
            train_probs: List[float] = []

            for bag in train_bags:
                ordered = order_bag_frames(bag, ordering=external_ordering, rng=rng)
                x = torch.from_numpy(ordered["x"]).to(device)
                y = torch.tensor([int(ordered["label"])], dtype=torch.long, device=device)
                optimizer.zero_grad(set_to_none=True)
                logits, _ = _forward_aggregator(model, x)
                loss = criterion(logits.unsqueeze(0), y)
                loss.backward()
                optimizer.step()
                running_loss += float(loss.detach().cpu())
                train_labels.append(int(ordered["label"]))
                train_probs.append(float(torch.softmax(logits.detach().float(), dim=0)[1].cpu()))

            if scheduler is not None:
                scheduler.step()

            val_logits_ep, val_labels_ep, _, _ = _collect_split_outputs(model, val_bags, ordering, device)
            val_probs_ep = softmax_with_temperature(val_logits_ep, 1.0)[:, 1]
            val_auc = _binary_auroc(val_labels_ep, val_probs_ep)
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": running_loss / max(len(train_bags), 1),
                    "train_auroc": _binary_auroc(train_labels, train_probs),
                    "val_auroc": val_auc,
                }
            )

            if best_epoch == 0 or val_auc > best_val_auc:
                best_val_auc = val_auc
                best_epoch = epoch
                patience_counter = 0
                save_clean_checkpoint(
                    ckpt_path,
                    model=model,
                    metadata={
                        **base_meta,
                        "best_epoch": int(best_epoch),
                        "best_val_auc": float(best_val_auc),
                    },
                    inference_only=True,
                )
            else:
                patience_counter += 1
                if patience_counter >= int(config.patience):
                    break

        model, _ = load_aggregator_checkpoint(ckpt_path, device=device, method=method, eval_mode=True, freeze=True)
    else:
        val_logits_ep, val_labels_ep, _, _ = _collect_split_outputs(model, val_bags, ordering, device)
        val_probs_ep = softmax_with_temperature(val_logits_ep, 1.0)[:, 1]
        best_val_auc = _binary_auroc(val_labels_ep, val_probs_ep)
        best_epoch = 0
        save_clean_checkpoint(
            ckpt_path,
            model=model,
            metadata={
                **base_meta,
                "best_epoch": 0,
                "best_val_auc": float(best_val_auc),
            },
            inference_only=True,
        )

    val_logits, val_labels, val_patient_rows, _ = _collect_split_outputs(model, val_bags, ordering, device)
    test_logits, test_labels, test_patient_rows, test_instance_rows = _collect_split_outputs(
        model, test_bags, ordering, device
    )

    if config.fit_temperature and is_trainable and len(np.unique(val_labels)) >= 2:
        cal = calibrate_fold_logits(
            val_logits,
            val_labels,
            test_logits=test_logits if len(test_bags) else None,
            test_labels=test_labels if len(test_bags) else None,
        )
        temperature = float(cal["temperature"])
        val_ce_ts = cal["val_ce_prob_calibrated"]
        test_ce_ts = cal.get("test_ce_prob_calibrated", np.zeros((0,), dtype=np.float64))
    else:
        temperature = 1.0
        val_ce_ts = softmax_with_temperature(val_logits, 1.0)[:, 1]
        test_ce_ts = (
            softmax_with_temperature(test_logits, 1.0)[:, 1]
            if len(test_bags)
            else np.zeros((0,), dtype=np.float64)
        )

    # Record fitted inner-val temperature inside checkpoint metadata cleanly.
    save_clean_checkpoint(
        ckpt_path,
        model=model,
        metadata={
            **base_meta,
            "best_epoch": int(best_epoch),
            "best_val_auc": float(best_val_auc),
            "temperature": float(temperature),
        },
        inference_only=True,
    )

    threshold = float(config.threshold)
    for idx, row in enumerate(val_patient_rows):
        p_cal = float(val_ce_ts[idx])
        pred = int(p_cal >= threshold)
        row.update(
            {
                "fold": int(fold_id),
                "temperature": temperature,
                "prob_ce": p_cal,
                "pred_label": pred,
                "pred_class": "CE" if pred == 1 else "AE",
            }
        )
    for idx, row in enumerate(test_patient_rows):
        p_cal = float(test_ce_ts[idx])
        pred = int(p_cal >= threshold)
        row.update(
            {
                "fold": int(fold_id),
                "temperature": temperature,
                "prob_ce": p_cal,
                "pred_label": pred,
                "pred_class": "CE" if pred == 1 else "AE",
            }
        )
    for row in test_instance_rows:
        row["fold"] = int(fold_id)

    pred_fields = [
        "patient_id",
        "label",
        "fold",
        "split",
        "n_images",
        "logit_ae",
        "logit_ce",
        "temperature",
        "prob_ce_raw",
        "prob_ce",
        "pred_label",
        "pred_class",
        "max_attention",
        "attention_entropy",
    ]
    _write_csv(fold_dir / "val_predictions.csv", val_patient_rows, pred_fields)
    if test_patient_rows:
        _write_csv(fold_dir / "test_predictions.csv", test_patient_rows, pred_fields)
        _write_csv(
            fold_dir / "test_attention.csv",
            test_instance_rows,
            ["patient_id", "label", "fold", "split", "image_index", "image_key", "image_prob_ce", "attention_weight"],
        )

    val_metrics_raw = _binary_metrics(val_labels, [r["prob_ce_raw"] for r in val_patient_rows], threshold)
    val_metrics_ts = _binary_metrics(val_labels, [r["prob_ce"] for r in val_patient_rows], threshold)
    test_metrics_raw = (
        _binary_metrics(test_labels, [r["prob_ce_raw"] for r in test_patient_rows], threshold)
        if test_patient_rows
        else None
    )
    test_metrics_ts = (
        _binary_metrics(test_labels, [r["prob_ce"] for r in test_patient_rows], threshold)
        if test_patient_rows
        else None
    )

    fold_result: Dict[str, Any] = {
        "fold": int(fold_id),
        "aggregator": method,
        "ordering": ordering,
        "input_dim": input_dim,
        "best_epoch": int(best_epoch),
        "best_val_auroc": float(best_val_auc),
        "temperature": temperature,
        "n_train": len(train_bags),
        "n_val": len(val_bags),
        "n_test": len(test_bags),
        "val_metrics_raw": val_metrics_raw,
        "val_metrics_calibrated": val_metrics_ts,
        "test_metrics_raw": test_metrics_raw,
        "test_metrics_calibrated": test_metrics_ts,
        "checkpoint": ckpt_path.name,
        "history": history,
    }
    save_json(fold_dir / "fold_results.json", fold_result)
    fold_result["_val_rows"] = val_patient_rows
    fold_result["_test_rows"] = test_patient_rows
    return fold_result


def _discover_fold_npz(feature_dir: Path, fold_id: int) -> Path:
    candidates = [
        feature_dir / f"fold_{fold_id}" / "features.npz",
        feature_dir / f"fold_{fold_id}_features.npz",
    ]
    for path in candidates:
        if path.is_file():
            return path
    globbed = sorted(feature_dir.glob(f"fold_{fold_id}*embeddings*.npz"))
    if len(globbed) == 1:
        return globbed[0]
    raise FileNotFoundError(
        f"Could not find Stage-1 feature NPZ for fold {fold_id} in {feature_dir}."
    )


def _summarize_per_fold(fold_results: Sequence[Mapping[str, Any]], key: str) -> Dict[str, Dict[str, float]]:
    valid = [r[key] for r in fold_results if r.get(key) is not None]
    if not valid:
        return {}
    metric_names = [m for m, v in valid[0].items() if isinstance(v, (int, float)) and m != "threshold"]
    out: Dict[str, Dict[str, float]] = {}
    for metric in metric_names:
        vals = np.asarray([float(item[metric]) for item in valid], dtype=np.float64)
        out[metric] = {
            "mean": float(vals.mean()),
            "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
        }
    return out


def train_stage2_cv(
    feature_dir: Union[str, Path],
    output_dir: Union[str, Path],
    config: Stage2Config,
    *,
    folds: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Run multi-fold Stage-2 MIL training, fit fold temperatures, and export OOF predictions."""
    feat_root = Path(feature_dir)
    out_root = ensure_dir(output_dir)

    if folds is not None:
        selected_folds = sorted(int(f) for f in folds)
    else:
        found = sorted(
            int(p.name.split("_")[-1])
            for p in feat_root.iterdir()
            if p.is_dir() and p.name.startswith("fold_") and p.name.split("_")[-1].isdigit()
        )
        if not found:
            raise FileNotFoundError(f"No fold_* feature directories found in {feat_root}.")
        selected_folds = found

    fold_results: List[Dict[str, Any]] = []
    temperatures: Dict[int, float] = {}
    all_val_test_rows: List[Dict[str, Any]] = []
    oof_rows: List[Dict[str, Any]] = []

    for fold_id in selected_folds:
        npz_path = _discover_fold_npz(feat_root, fold_id)
        res = train_stage2_fold(npz_path, fold_id=fold_id, output_dir=out_root, config=config)
        temperatures[fold_id] = float(res["temperature"])
        val_rows = res.pop("_val_rows", [])
        test_rows = res.pop("_test_rows", [])
        all_val_test_rows.extend(val_rows)
        all_val_test_rows.extend(test_rows)
        oof_rows.extend(test_rows)
        fold_results.append(res)

    save_temperatures(
        temperatures,
        out_root / "temperatures.json",
        metadata={"aggregator": canonical_aggregator_name(config.aggregator), "seed": int(config.seed)},
    )

    pred_fields = [
        "patient_id",
        "label",
        "fold",
        "split",
        "n_images",
        "logit_ae",
        "logit_ce",
        "temperature",
        "prob_ce_raw",
        "prob_ce",
        "pred_label",
        "pred_class",
        "max_attention",
        "attention_entropy",
    ]
    if all_val_test_rows:
        _write_csv(out_root / "all_split_logits.csv", all_val_test_rows, pred_fields)
    if oof_rows:
        _write_csv(out_root / "oof_predictions.csv", oof_rows, pred_fields)

    summary: Dict[str, Any] = {
        "stage": "stage2_aggregator",
        "aggregator": canonical_aggregator_name(config.aggregator),
        "config": asdict(config),
        "folds_run": selected_folds,
        "temperatures": {str(k): v for k, v in sorted(temperatures.items())},
        "per_fold_test_raw_mean_sd": _summarize_per_fold(fold_results, "test_metrics_raw"),
        "per_fold_test_calibrated_mean_sd": _summarize_per_fold(fold_results, "test_metrics_calibrated"),
        "folds": [{k: v for k, v in r.items() if k != "history"} for r in fold_results],
    }
    save_json(out_root / "cv_summary.json", summary)
    return summary
