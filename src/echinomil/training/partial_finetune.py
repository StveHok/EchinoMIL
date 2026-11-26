"""Stage-2 partial encoder fine-tuning ablation (last-block and last-stage).

Unfreezes either the final Swin-T block + terminal LayerNorm (``last_block``)
or the entire final Swin-T stage (both blocks) + terminal LayerNorm
(``last_stage``) jointly with the Gated Attention MIL aggregator, while
keeping the earlier Swin-T stages, classification head, and 1-d image CE
probability branch strictly frozen.
"""

from __future__ import annotations

import csv
import math
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from echinomil.calibration.temperature import (
    DEFAULT_THRESHOLD,
    calibrate_fold_logits,
    save_temperatures,
    softmax_with_temperature,
)
from echinomil.data.roi import get_eval_transform
from echinomil.models.checkpoint import load_aggregator_checkpoint, load_encoder_checkpoint
from echinomil.models.encoders import EchinoEncoder
from echinomil.models.partial_mil import (
    PartialFineTuneMIL,
    apply_encoder_delta_state_dict,
    canonical_partial_variant,
    encoder_delta_state_dict,
    frozen_encoder_state_sha256,
)
from echinomil.utils import ensure_dir, get_device, parse_label, save_json, seed_everything


@dataclass
class PartialFinetuneConfig:
    """Hyperparameters for Stage-2 partial Swin-T + Gated Attention fine-tuning."""

    variant: str = "last_block"
    input_size: int = 224
    max_frames_per_forward: int = 8
    grad_accum_steps: int = 8
    grad_clip_norm: float = 1.0
    epochs: int = 50
    patience: int = 10
    encoder_lr: float = 5.0e-6
    aggregator_lr: float = 1.0e-4
    encoder_weight_decay: float = 1.0e-3
    aggregator_weight_decay: float = 1.0e-4
    amp: bool = True
    fit_temperature: bool = True
    seed: int = 44
    device: str = "auto"
    threshold: float = DEFAULT_THRESHOLD

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any], variant_override: Optional[str] = None) -> "PartialFinetuneConfig":
        merged: Dict[str, Any] = {}
        for top_key in ("seed", "threshold"):
            if top_key in payload:
                merged[top_key] = payload[top_key]
        section = payload.get("partial_finetune", payload)
        if isinstance(section, Mapping):
            merged.update(section)
        valid = cls.__dataclass_fields__.keys()
        filtered = {k: v for k, v in merged.items() if k in valid}
        if variant_override:
            filtered["variant"] = variant_override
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
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2.0) / (pos * neg))


def _binary_metrics(labels: Sequence[int], probs: Sequence[float], threshold: float = DEFAULT_THRESHOLD) -> Dict[str, float]:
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
        "f1": float(f1),
        "brier": brier,
        "nll": nll,
        "threshold": float(threshold),
    }


class _PatientBagImageDataset(Dataset):
    """Patient-grouped image bags with frozen Stage-1 per-frame CE probabilities."""

    def __init__(self, bags: Sequence[Mapping[str, Any]], transform: Any) -> None:
        self.bags = list(bags)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.bags)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        bag = self.bags[idx]
        tensors = []
        for path in bag["image_paths"]:
            with Image.open(path) as img:
                tensors.append(self.transform(img.convert("RGB")))
        return {
            "patient_id": bag["patient_id"],
            "label": int(bag["label"]),
            "split": bag["split"],
            "images": torch.stack(tensors, dim=0),
            "fixed_probs": torch.as_tensor(bag["fixed_probs"], dtype=torch.float32),
            "image_keys": list(bag["image_keys"]),
        }


def _load_patient_bags_with_fixed_probs(
    fold_manifest_csv: Path,
    features_npz: Optional[Path],
    parent_encoder: EchinoEncoder,
    input_size: int,
    device: torch.device,
) -> Dict[str, List[Dict[str, Any]]]:
    with fold_manifest_csv.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Empty fold manifest: {fold_manifest_csv}")

    fixed_prob_map: Dict[Tuple[str, str], float] = {}
    if features_npz is not None and features_npz.is_file():
        with np.load(features_npz, allow_pickle=True) as data:
            pids = [str(v) for v in (data["patient_ids"] if "patient_ids" in data.files else data["group_ids"])]
            paths = [str(v) for v in data["image_paths"]]
            probs = np.asarray(data["ce_probs"], dtype=np.float32)
            for pid, pth, pr in zip(pids, paths, probs):
                fixed_prob_map[(pid, Path(pth).name.casefold())] = float(pr)

    transform = get_eval_transform(int(input_size))
    grouped: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        pid = str(row.get("patient_id") or row.get("group_id")).strip()
        split = str(row["split"]).strip().lower()
        label = parse_label(row["label"])
        img_path = str(row["image_path"])
        img_key = str(row.get("image_key") or Path(img_path).name)
        lookup_key = (pid, Path(img_path).name.casefold())

        if lookup_key in fixed_prob_map:
            prob = fixed_prob_map[lookup_key]
        else:
            with Image.open(img_path) as img:
                x = transform(img.convert("RGB")).unsqueeze(0).to(device)
            with torch.inference_mode():
                logits, _ = parent_encoder.forward_features(x)
                prob = float(torch.softmax(logits.float(), dim=1)[0, 1].cpu())

        if pid not in grouped:
            grouped[pid] = {
                "patient_id": pid,
                "label": label,
                "split": split,
                "image_paths": [],
                "image_keys": [],
                "fixed_probs": [],
            }
        grouped[pid]["image_paths"].append(img_path)
        grouped[pid]["image_keys"].append(img_key)
        grouped[pid]["fixed_probs"].append(prob)

    by_split: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for pid in sorted(grouped):
        bag = grouped[pid]
        by_split[bag["split"]].append(bag)
    return by_split


def _validation_is_better(candidate: Mapping[str, Any], incumbent: Optional[Mapping[str, Any]]) -> bool:
    if incumbent is None:
        return True
    if float(candidate["auroc"]) != float(incumbent["auroc"]):
        return float(candidate["auroc"]) > float(incumbent["auroc"])
    if float(candidate["nll"]) != float(incumbent["nll"]):
        return float(candidate["nll"]) < float(incumbent["nll"])
    return int(candidate["epoch"]) < int(incumbent["epoch"])


@torch.inference_mode()
def _evaluate_partial_dataset(
    model: PartialFineTuneMIL,
    dataset: _PatientBagImageDataset,
    device: torch.device,
    *,
    use_amp: bool,
    threshold: float = DEFAULT_THRESHOLD,
) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, Any]], Dict[str, float]]:
    model.eval()
    logits_list: List[np.ndarray] = []
    labels_list: List[int] = []
    rows: List[Dict[str, Any]] = []
    for idx in range(len(dataset)):
        item = dataset[idx]
        images = item["images"].to(device)
        fixed_probs = item["fixed_probs"].to(device)
        logits, weights = model(images, fixed_probs=fixed_probs, amp=use_amp)
        logits_np = logits.detach().float().cpu().numpy().astype(np.float64)
        weights_np = weights.detach().float().cpu().numpy().astype(np.float64)
        prob_raw = float(softmax_with_temperature(logits_np, 1.0)[1])
        entropy = float(-np.sum(weights_np * np.log(np.clip(weights_np, 1e-12, 1.0))))
        norm_entropy = float(entropy / math.log(len(weights_np))) if len(weights_np) >= 2 else 0.0
        logits_list.append(logits_np)
        labels_list.append(int(item["label"]))
        rows.append(
            {
                "patient_id": item["patient_id"],
                "label": int(item["label"]),
                "split": item["split"],
                "n_images": int(len(weights_np)),
                "logit_ae": float(logits_np[0]),
                "logit_ce": float(logits_np[1]),
                "prob_ce_raw": prob_raw,
                "max_attention": float(np.max(weights_np)) if len(weights_np) else 0.0,
                "attention_entropy": norm_entropy,
            }
        )
    logits_arr = np.stack(logits_list, axis=0) if logits_list else np.zeros((0, 2), dtype=np.float64)
    labels_arr = np.asarray(labels_list, dtype=np.int64)
    metrics = _binary_metrics(labels_arr, [r["prob_ce_raw"] for r in rows], threshold=threshold)
    return logits_arr, labels_arr, rows, metrics


def train_partial_mil_fold(
    encoder_checkpoint: Union[str, Path],
    aggregator_checkpoint: Union[str, Path],
    fold_manifest_csv: Union[str, Path],
    fold_id: int,
    output_dir: Union[str, Path],
    config: PartialFinetuneConfig,
    *,
    features_npz: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Run audited partial Swin-T + Gated Attention fine-tuning on one outer fold."""
    variant = canonical_partial_variant(config.variant)
    fold_seed = int(config.seed) + int(fold_id) * 1000
    seed_everything(fold_seed)
    device = get_device(config.device)
    use_amp = bool(config.amp and device.type == "cuda")

    fold_dir = ensure_dir(Path(output_dir) / f"fold_{int(fold_id)}")
    encoder, enc_meta = load_encoder_checkpoint(encoder_checkpoint, device=device, eval_mode=True, freeze=False)
    aggregator, _ = load_aggregator_checkpoint(aggregator_checkpoint, device=device, eval_mode=True, freeze=False)
    input_size = int(enc_meta.get("input_size", config.input_size))

    model = PartialFineTuneMIL(
        encoder=encoder,
        aggregator=aggregator,
        variant=variant,
        max_frames_per_forward=int(config.max_frames_per_forward),
    ).to(device)
    optimizer, audit = model.build_optimizer(
        encoder_lr=float(config.encoder_lr),
        aggregator_lr=float(config.aggregator_lr),
        encoder_weight_decay=float(config.encoder_weight_decay),
        aggregator_weight_decay=float(config.aggregator_weight_decay),
    )
    trainable_encoder_names = list(audit["encoder_trainable_names"])
    frozen_hash_before = frozen_encoder_state_sha256(model.encoder, trainable_encoder_names)

    by_split = _load_patient_bags_with_fixed_probs(
        Path(fold_manifest_csv),
        Path(features_npz) if features_npz is not None else None,
        parent_encoder=model.encoder,
        input_size=input_size,
        device=device,
    )
    if not by_split["train"] or not by_split["val"]:
        raise ValueError(f"Partial MIL fold {fold_id} requires non-empty train and val splits.")

    transform = get_eval_transform(input_size)
    datasets = {
        split: _PatientBagImageDataset(bags, transform=transform)
        for split, bags in by_split.items()
    }

    counts = Counter(int(b["label"]) for b in by_split["train"])
    n_total = len(by_split["train"])
    class_weights = torch.tensor(
        [n_total / (2.0 * max(counts.get(0, 0), 1)), n_total / (2.0 * max(counts.get(1, 0), 1))],
        dtype=torch.float32,
        device=device,
    )

    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    trainable_all = [p for p in model.parameters() if p.requires_grad]

    best_state: Optional[Dict[str, Any]] = None
    epochs_no_improve = 0
    history: List[Dict[str, Any]] = []
    ckpt_path = fold_dir / f"fold_{int(fold_id)}_best_partial.pth"
    grad_accum = max(1, int(config.grad_accum_steps))

    for epoch in range(1, int(config.epochs) + 1):
        started = time.perf_counter()
        model.set_train_mode()
        optimizer.zero_grad(set_to_none=True)

        order = np.random.permutation(len(datasets["train"])).tolist()
        running_loss = 0.0
        for pos, bag_idx in enumerate(order):
            bag = datasets["train"][bag_idx]
            images = bag["images"].to(device)
            fixed_probs = bag["fixed_probs"].to(device)
            label = torch.tensor([int(bag["label"])], dtype=torch.long, device=device)
            group_start = (pos // grad_accum) * grad_accum
            group_size = min(grad_accum, len(order) - group_start)

            logits, _ = model(images, fixed_probs=fixed_probs, amp=use_amp)
            loss = F.cross_entropy(logits.float().unsqueeze(0), label, weight=class_weights)
            scaler.scale(loss / group_size).backward()
            running_loss += float(loss.detach().cpu())

            if (pos + 1) % grad_accum == 0 or (pos + 1) == len(order):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_all, float(config.grad_clip_norm))
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

        _, _, _, val_metrics = _evaluate_partial_dataset(
            model,
            datasets["val"],
            device,
            use_amp=use_amp,
            threshold=float(config.threshold),
        )
        elapsed = time.perf_counter() - started
        history.append(
            {
                "epoch": epoch,
                "train_loss": running_loss / max(len(order), 1),
                "val_auroc": val_metrics["auroc"],
                "val_nll": val_metrics["nll"],
                "elapsed_seconds": elapsed,
            }
        )

        candidate = {"epoch": epoch, "auroc": val_metrics["auroc"], "nll": val_metrics["nll"]}
        if _validation_is_better(candidate, best_state):
            best_state = candidate
            epochs_no_improve = 0
            delta_sd = encoder_delta_state_dict(model.encoder, trainable_encoder_names)
            agg_sd = {k: v.detach().cpu().clone() for k, v in model.aggregator.state_dict().items()}
            torch.save(
                {
                    "schema_version": 1,
                    "stage": "partial_finetune_mil",
                    "variant": variant,
                    "fold_id": int(fold_id),
                    "best_epoch": int(epoch),
                    "val_metrics": dict(val_metrics),
                    "encoder_trainable_names": list(trainable_encoder_names),
                    "frozen_encoder_state_sha256": frozen_hash_before,
                    "encoder_delta_state_dict": delta_sd,
                    "aggregator_state_dict": agg_sd,
                },
                ckpt_path,
            )
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= int(config.patience):
                break

        if frozen_encoder_state_sha256(model.encoder, trainable_encoder_names) != frozen_hash_before:
            raise RuntimeError("Frozen Swin-T encoder parameters drifted during partial fine-tuning.")

    best_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    apply_encoder_delta_state_dict(
        model.encoder,
        best_ckpt["encoder_delta_state_dict"],
        trainable_encoder_names,
    )
    model.aggregator.load_state_dict(best_ckpt["aggregator_state_dict"], strict=True)
    if frozen_encoder_state_sha256(model.encoder, trainable_encoder_names) != frozen_hash_before:
        raise RuntimeError("Frozen Swin-T encoder hash mismatch after reloading best partial checkpoint.")

    val_logits, val_labels, val_rows, _ = _evaluate_partial_dataset(
        model, datasets["val"], device, use_amp=False, threshold=float(config.threshold)
    )
    test_logits, test_labels, test_rows, _ = (
        _evaluate_partial_dataset(
            model, datasets["test"], device, use_amp=False, threshold=float(config.threshold)
        )
        if len(datasets["test"]) > 0
        else (np.zeros((0, 2), dtype=np.float64), np.zeros((0,), dtype=np.int64), [], {})
    )

    if config.fit_temperature and len(np.unique(val_labels)) >= 2:
        cal = calibrate_fold_logits(
            val_logits,
            val_labels,
            test_logits=test_logits if len(test_rows) else None,
            test_labels=test_labels if len(test_rows) else None,
        )
        temperature = float(cal["temperature"])
        val_ce_ts = cal["val_ce_prob_calibrated"]
        test_ce_ts = cal.get("test_ce_prob_calibrated", np.zeros((0,), dtype=np.float64))
    else:
        temperature = 1.0
        val_ce_ts = softmax_with_temperature(val_logits, 1.0)[:, 1]
        test_ce_ts = softmax_with_temperature(test_logits, 1.0)[:, 1] if len(test_rows) else np.zeros((0,))

    best_ckpt["temperature"] = temperature
    torch.save(best_ckpt, ckpt_path)

    threshold = float(config.threshold)
    for idx, row in enumerate(val_rows):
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
    for idx, row in enumerate(test_rows):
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
    for name, data_rows in (("val_predictions.csv", val_rows), ("test_predictions.csv", test_rows)):
        if data_rows:
            with (fold_dir / name).open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=pred_fields, lineterminator="\n")
                writer.writeheader()
                writer.writerows(data_rows)

    result: Dict[str, Any] = {
        "fold": int(fold_id),
        "variant": variant,
        "best_epoch": int(best_ckpt["best_epoch"]),
        "temperature": temperature,
        "frozen_encoder_state_sha256": frozen_hash_before,
        "encoder_trainable_parameters": int(audit["encoder_trainable_parameters"]),
        "aggregator_trainable_parameters": int(audit["aggregator_trainable_parameters"]),
        "val_metrics_calibrated": _binary_metrics(val_labels, [r["prob_ce"] for r in val_rows], threshold),
        "test_metrics_calibrated": (
            _binary_metrics(test_labels, [r["prob_ce"] for r in test_rows], threshold) if test_rows else None
        ),
        "checkpoint": ckpt_path.name,
        "history": history,
    }
    save_json(fold_dir / "fold_results.json", result)
    result["_test_rows"] = test_rows
    return result


def train_partial_mil_cv(
    stage1_dir: Union[str, Path],
    stage2_dir: Union[str, Path],
    output_dir: Union[str, Path],
    config: PartialFinetuneConfig,
    *,
    folds: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Run multi-fold partial Swin-T + Gated Attention MIL fine-tuning."""
    s1_root = Path(stage1_dir)
    s2_root = Path(stage2_dir)
    out_root = ensure_dir(output_dir)

    if folds is not None:
        selected_folds = sorted(int(f) for f in folds)
    else:
        selected_folds = sorted(
            int(p.name.split("_")[-1])
            for p in s1_root.iterdir()
            if p.is_dir() and p.name.startswith("fold_") and p.name.split("_")[-1].isdigit()
        )
        if not selected_folds:
            raise FileNotFoundError(f"No fold_* directories found in {s1_root}.")

    fold_results: List[Dict[str, Any]] = []
    temperatures: Dict[int, float] = {}
    oof_rows: List[Dict[str, Any]] = []

    for fold_id in selected_folds:
        enc_ckpt = s1_root / f"fold_{fold_id}" / "best_model.pth"
        manifest_csv = s1_root / f"fold_{fold_id}" / "manifest_fold.csv"
        feat_npz = s1_root / f"fold_{fold_id}" / "features.npz"
        agg_candidates = [
            s2_root / f"fold_{fold_id}" / f"fold_{fold_id}_best_aggregator.pth",
            s2_root / f"fold_{fold_id}" / "best_aggregator.pth",
            s2_root / f"fold_{fold_id}_best_aggregator.pth",
        ]
        agg_ckpt = next((p for p in agg_candidates if p.is_file()), None)
        if agg_ckpt is None:
            raise FileNotFoundError(f"Missing Stage-2 aggregator checkpoint for fold {fold_id} in {s2_root}.")

        res = train_partial_mil_fold(
            encoder_checkpoint=enc_ckpt,
            aggregator_checkpoint=agg_ckpt,
            fold_manifest_csv=manifest_csv,
            fold_id=fold_id,
            output_dir=out_root,
            config=config,
            features_npz=feat_npz if feat_npz.is_file() else None,
        )
        temperatures[fold_id] = float(res["temperature"])
        oof_rows.extend(res.pop("_test_rows", []))
        fold_results.append(res)

    save_temperatures(
        temperatures,
        out_root / "temperatures.json",
        metadata={"variant": canonical_partial_variant(config.variant), "seed": int(config.seed)},
    )
    if oof_rows:
        pred_fields = list(oof_rows[0].keys())
        with (out_root / "oof_predictions.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=pred_fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(oof_rows)

    valid_test = [r["test_metrics_calibrated"] for r in fold_results if r.get("test_metrics_calibrated")]
    per_fold_summary: Dict[str, Dict[str, float]] = {}
    if valid_test:
        for metric in [m for m, v in valid_test[0].items() if isinstance(v, (int, float)) and m != "threshold"]:
            vals = np.asarray([float(item[metric]) for item in valid_test], dtype=np.float64)
            per_fold_summary[metric] = {
                "mean": float(vals.mean()),
                "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
            }

    summary: Dict[str, Any] = {
        "stage": "partial_finetune_mil",
        "variant": canonical_partial_variant(config.variant),
        "config": asdict(config),
        "folds_run": selected_folds,
        "temperatures": {str(k): v for k, v in sorted(temperatures.items())},
        "per_fold_test_calibrated_mean_sd": per_fold_summary,
        "folds": [{k: v for k, v in r.items() if k != "history"} for r in fold_results],
    }
    save_json(out_root / "cv_summary.json", summary)
    return summary
