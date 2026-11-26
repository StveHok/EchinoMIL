"""Stage-1 image-level encoder training and 769-d / 1409-d feature extraction.

Implements five-fold patient-grouped training for Swin-T (primary backbone,
224x224, 768-d embedding + 1-d CE probability = 769-d) and EfficientNet-B2
(ablation backbone, 384x384, 1408-d + 1-d = 1409-d):
- Inverse-frequency class-weighted CrossEntropyLoss with label smoothing (0.1)
- Frozen-backbone warm-up epochs followed by differential-LR cosine annealing
- Mixup applied during the first 80% of epochs
- Inner-validation image AUROC checkpoint selection with early stopping
- Strict FP32 extraction of per-fold features (.npz) and image predictions (.csv)
"""

from __future__ import annotations

import csv
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader, Dataset

from echinomil.calibration.temperature import DEFAULT_THRESHOLD
from echinomil.data.roi import get_eval_transform, get_train_transform
from echinomil.models.checkpoint import load_encoder_checkpoint, save_clean_checkpoint
from echinomil.models.encoders import EchinoEncoder, build_encoder
from echinomil.utils import (
    ensure_dir,
    get_device,
    label_to_name,
    parse_label,
    save_json,
    seed_everything,
)


@dataclass
class Stage1Config:
    """Hyperparameters for Stage-1 image encoder cross-validation."""

    backbone: str = "swin_t"
    pretrained: bool = True
    input_size: int = 224
    batch_size: int = 16
    epochs: int = 50
    freeze_epochs: int = 5
    warmup_epochs: int = 5
    patience: int = 8
    lr_head: float = 3.0e-4
    lr_backbone: float = 5.0e-6
    weight_decay: float = 1.0e-3
    dropout: float = 0.35
    label_smoothing: float = 0.1
    mixup_alpha: float = 0.15
    mixup_epoch_fraction: float = 0.8
    num_workers: int = 0
    amp: bool = True
    seed: int = 44
    device: str = "auto"
    threshold: float = DEFAULT_THRESHOLD
    extract_batch_size: int = 32

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "Stage1Config":
        """Build Stage1Config from a YAML dict (supports nested 'stage1' block)."""
        merged: Dict[str, Any] = {}
        if "seed" in payload:
            merged["seed"] = payload["seed"]
        if "threshold" in payload:
            merged["threshold"] = payload["threshold"]
        section = payload.get("stage1", payload)
        if isinstance(section, Mapping):
            merged.update(section)
        valid = cls.__dataclass_fields__.keys()
        filtered = {k: v for k, v in merged.items() if k in valid}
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
    f1 = 2.0 * precision * sensitivity / (precision + sensitivity) if (precision + sensitivity) else 0.0
    accuracy = (tp + tn) / max(len(y), 1)
    return {
        "auroc": _binary_auroc(y, p),
        "accuracy": float(accuracy),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "precision": float(precision),
        "f1": float(f1),
        "threshold": float(threshold),
    }


def _mixup_batch(
    images: torch.Tensor,
    labels: torch.Tensor,
    alpha: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    if alpha <= 0.0 or images.size(0) < 2:
        return images, labels, labels, 1.0
    lam = float(np.random.beta(alpha, alpha))
    index = torch.randperm(images.size(0), device=images.device)
    mixed = lam * images + (1.0 - lam) * images[index]
    return mixed, labels, labels[index], lam


class _FoldImageDataset(Dataset):
    """Lightweight image dataset for Stage-1 training and feature export."""

    def __init__(self, rows: Sequence[Mapping[str, Any]], transform: Any) -> None:
        self.rows = list(rows)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str, str, str, str]:
        row = self.rows[idx]
        image_path = str(row.get("roi_path") or row["image_path"])
        with Image.open(image_path) as img:
            rgb = img.convert("RGB")
            tensor = self.transform(rgb) if self.transform is not None else rgb
        label = parse_label(row["label"])
        patient_id = str(row["patient_id"])
        image_key = str(row.get("image_key") or Path(image_path).name)
        split = str(row.get("split", ""))
        return tensor, label, patient_id, image_path, image_key, split


def _normalize_manifest_rows(
    manifest_rows: Sequence[Mapping[str, Any]],
    base_dir: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    normalized: List[Dict[str, Any]] = []
    for row in manifest_rows:
        raw_path = str(row.get("roi_path") or row["image_path"])
        path = Path(raw_path)
        if not path.is_absolute() and base_dir is not None:
            path = (base_dir / path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Image file not found: {path}")
        patient_id = str(row.get("patient_id") or row.get("group_id")).strip()
        if not patient_id:
            raise ValueError("Manifest row is missing patient_id.")
        image_key = str(row.get("image_key") or path.name)
        normalized.append(
            {
                "patient_id": patient_id,
                "label": parse_label(row["label"]),
                "image_path": str(path),
                "image_key": image_key,
            }
        )
    return normalized


def _resolve_fold_rows(
    manifest_rows: Sequence[Mapping[str, Any]],
    split_assignments: Mapping[int, Mapping[str, str]],
    fold_id: int,
    base_dir: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    norm_rows = _normalize_manifest_rows(manifest_rows, base_dir=base_dir)
    if fold_id not in split_assignments:
        raise KeyError(f"Fold {fold_id} not found in split_assignments.")
    split_map = split_assignments[fold_id]
    assigned: List[Dict[str, Any]] = []
    for row in norm_rows:
        pid = row["patient_id"]
        if pid not in split_map:
            raise KeyError(f"Patient {pid!r} missing from split assignments for fold {fold_id}.")
        split_name = str(split_map[pid]).strip().lower()
        if split_name not in {"train", "val", "test"}:
            raise ValueError(f"Invalid split {split_name!r} for patient {pid!r} in fold {fold_id}.")
        assigned.append({**row, "split": split_name})
    return assigned


def _compute_inverse_frequency_weights(labels: Sequence[int], device: torch.device) -> torch.Tensor:
    counts = Counter(int(y) for y in labels)
    ae_count = max(counts.get(0, 0), 1)
    ce_count = max(counts.get(1, 0), 1)
    total = float(ae_count + ce_count)
    return torch.tensor([ce_count / total, ae_count / total], dtype=torch.float32, device=device)


def _train_one_epoch(
    model: EchinoEncoder,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
    mixup_alpha: float,
    use_mixup: bool,
) -> Tuple[float, float]:
    model.train()
    running_loss = 0.0
    total_samples = 0
    correct = 0
    for images, labels, _, _, _, _ in loader:
        images = images.to(device, non_blocking=(device.type == "cuda"))
        labels = labels.to(device, non_blocking=(device.type == "cuda"))
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            if use_mixup and mixup_alpha > 0.0:
                mixed, y_a, y_b, lam = _mixup_batch(images, labels, mixup_alpha)
                logits = model(mixed)
                loss = lam * criterion(logits, y_a) + (1.0 - lam) * criterion(logits, y_b)
            else:
                logits = model(images)
                loss = criterion(logits, labels)
        if use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        bs = int(images.size(0))
        running_loss += float(loss.detach().cpu()) * bs
        total_samples += bs
        preds = torch.argmax(logits.detach(), dim=1)
        correct += int((preds == labels).sum().item())
    avg_loss = running_loss / max(total_samples, 1)
    acc = correct / max(total_samples, 1)
    return avg_loss, acc


@torch.inference_mode()
def _evaluate_loader(
    model: EchinoEncoder,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
    threshold: float = DEFAULT_THRESHOLD,
) -> Dict[str, float]:
    model.eval()
    running_loss = 0.0
    total_samples = 0
    all_labels: List[int] = []
    all_probs: List[float] = []
    for images, labels, _, _, _, _ in loader:
        images = images.to(device, non_blocking=(device.type == "cuda"))
        labels_dev = labels.to(device, non_blocking=(device.type == "cuda"))
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels_dev)
        bs = int(images.size(0))
        running_loss += float(loss.detach().cpu()) * bs
        total_samples += bs
        probs = torch.softmax(logits.float(), dim=1)[:, 1].cpu().numpy().tolist()
        all_labels.extend(int(v) for v in labels.tolist())
        all_probs.extend(float(v) for v in probs)
    metrics = _binary_metrics(all_labels, all_probs, threshold=threshold)
    metrics["loss"] = running_loss / max(total_samples, 1)
    return metrics


@torch.inference_mode()
def extract_encoder_features(
    encoder: EchinoEncoder,
    rows: Sequence[Mapping[str, Any]],
    *,
    input_size: Optional[int] = None,
    device: Union[str, torch.device] = "auto",
    batch_size: int = 32,
    num_workers: int = 0,
    npz_path: Optional[Union[str, Path]] = None,
    csv_path: Optional[Union[str, Path]] = None,
    fold_id: Optional[int] = None,
) -> Dict[str, Any]:
    """Extract frozen Stage-1 pooled embeddings and uncalibrated image CE probabilities.

    Concatenates the ``D``-dimensional pooled embedding with the 1-dimensional
    uncalibrated image-level CE softmax probability into a ``(N, D + 1)`` matrix
    (769-d for Swin-T; 1,409-d for EfficientNet-B2). Runs strictly in FP32.
    """
    dev = get_device(device)
    encoder = encoder.to(dev)
    encoder.eval()
    resolved_size = int(input_size if input_size is not None else getattr(encoder, "input_size", 224))

    ds = _FoldImageDataset(rows, transform=get_eval_transform(resolved_size))
    loader = DataLoader(
        ds,
        batch_size=max(1, int(batch_size)),
        shuffle=False,
        num_workers=int(num_workers),
        pin_memory=(dev.type == "cuda"),
    )

    emb_chunks: List[np.ndarray] = []
    prob_chunks: List[np.ndarray] = []
    labels: List[int] = []
    patient_ids: List[str] = []
    image_paths: List[str] = []
    image_keys: List[str] = []
    splits: List[str] = []

    for images, batch_labels, batch_pids, batch_paths, batch_keys, batch_splits in loader:
        images = images.to(dev, dtype=torch.float32, non_blocking=(dev.type == "cuda"))
        out = encoder.extract_instance_outputs(images, include_image_prob=True)
        emb_chunks.append(out["embedding"].detach().float().cpu().numpy().astype(np.float32))
        prob_chunks.append(out["ce_prob"].detach().float().cpu().numpy().astype(np.float32))
        labels.extend(int(v) for v in batch_labels.tolist())
        patient_ids.extend(str(v) for v in batch_pids)
        image_paths.extend(str(v) for v in batch_paths)
        image_keys.extend(str(v) for v in batch_keys)
        splits.extend(str(v) for v in batch_splits)

    embeddings = np.concatenate(emb_chunks, axis=0).astype(np.float32)
    ce_probs = np.concatenate(prob_chunks, axis=0).astype(np.float32)
    features = np.concatenate([embeddings, ce_probs[:, None]], axis=1).astype(np.float32)
    labels_arr = np.asarray(labels, dtype=np.int64)

    payload: Dict[str, Any] = {
        "embeddings": embeddings,
        "ce_probs": ce_probs,
        "features": features,
        "labels": labels_arr,
        "splits": np.asarray(splits, dtype=object),
        "patient_ids": np.asarray(patient_ids, dtype=object),
        "image_paths": np.asarray(image_paths, dtype=object),
        "image_keys": np.asarray(image_keys, dtype=object),
    }

    if npz_path is not None:
        out_npz = Path(npz_path)
        out_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_npz, **payload)

    csv_rows: List[Dict[str, Any]] = []
    for idx in range(len(labels_arr)):
        csv_rows.append(
            {
                "patient_id": patient_ids[idx],
                "label": int(labels_arr[idx]),
                "fold": int(fold_id) if fold_id is not None else -1,
                "split": splits[idx],
                "image_key": image_keys[idx],
                "prob_ce_raw": float(ce_probs[idx]),
            }
        )

    if csv_path is not None:
        out_csv = Path(csv_path)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = ["patient_id", "label", "fold", "split", "image_key", "prob_ce_raw"]
        with out_csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
            writer.writeheader()
            writer.writerows(csv_rows)

    return {
        "n_images": int(len(labels_arr)),
        "embedding_dim": int(embeddings.shape[1]),
        "feature_dim": int(features.shape[1]),
        "npz_path": str(npz_path) if npz_path is not None else None,
        "csv_path": str(csv_path) if csv_path is not None else None,
        "rows": csv_rows,
    }


def _build_initial_optimizer_and_scheduler(
    model: EchinoEncoder,
    config: Stage1Config,
) -> Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler]:
    backbone_params, head_params = model.param_groups()
    if config.freeze_epochs > 0:
        model.set_backbone_requires_grad(False)
        optimizer = AdamW(head_params, lr=float(config.lr_head), weight_decay=float(config.weight_decay))
    else:
        model.set_backbone_requires_grad(True)
        optimizer = AdamW(
            [
                {"params": backbone_params, "lr": float(config.lr_backbone), "weight_decay": float(config.weight_decay)},
                {"params": head_params, "lr": float(config.lr_head), "weight_decay": float(config.weight_decay)},
            ]
        )

    total_epochs = max(1, int(config.epochs))
    warmup_iters = min(int(config.warmup_epochs), max(0, total_epochs - 1))
    if warmup_iters > 0:
        warmup = LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_iters)
        cosine = CosineAnnealingLR(optimizer, T_max=max(1, total_epochs - warmup_iters))
        scheduler: torch.optim.lr_scheduler.LRScheduler = SequentialLR(
            optimizer, schedulers=[warmup, cosine], milestones=[warmup_iters]
        )
    else:
        scheduler = CosineAnnealingLR(optimizer, T_max=total_epochs)
    return optimizer, scheduler


def train_stage1_fold(
    manifest_rows: Sequence[Mapping[str, Any]],
    split_assignments: Mapping[int, Mapping[str, str]],
    fold_id: int,
    output_dir: Union[str, Path],
    config: Stage1Config,
    *,
    base_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Train one outer CV fold of the Stage-1 image encoder and export features."""
    seed_everything(int(config.seed) + int(fold_id))
    device = get_device(config.device)
    use_amp = bool(config.amp and device.type == "cuda")

    fold_dir = ensure_dir(Path(output_dir) / f"fold_{int(fold_id)}")
    fold_rows = _resolve_fold_rows(manifest_rows, split_assignments, int(fold_id), base_dir=base_dir)
    train_rows = [r for r in fold_rows if r["split"] == "train"]
    val_rows = [r for r in fold_rows if r["split"] == "val"]
    test_rows = [r for r in fold_rows if r["split"] == "test"]
    if not train_rows or not val_rows:
        raise ValueError(f"Fold {fold_id} must contain non-empty train and val splits.")

    with (fold_dir / "manifest_fold.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["split", "patient_id", "label", "image_key", "image_path"],
            lineterminator="\n",
        )
        writer.writeheader()
        for r in fold_rows:
            writer.writerow(
                {
                    "split": r["split"],
                    "patient_id": r["patient_id"],
                    "label": label_to_name(r["label"]),
                    "image_key": r["image_key"],
                    "image_path": r["image_path"],
                }
            )

    train_ds = _FoldImageDataset(train_rows, transform=get_train_transform(int(config.input_size)))
    val_ds = _FoldImageDataset(val_rows, transform=get_eval_transform(int(config.input_size)))
    test_ds = _FoldImageDataset(test_rows, transform=get_eval_transform(int(config.input_size)))

    train_gen = torch.Generator()
    train_gen.manual_seed(int(config.seed) + int(fold_id))
    drop_last = len(train_ds) > int(config.batch_size)
    train_loader = DataLoader(
        train_ds,
        batch_size=max(1, min(int(config.batch_size), len(train_ds))),
        shuffle=True,
        num_workers=int(config.num_workers),
        pin_memory=(device.type == "cuda"),
        drop_last=drop_last,
        generator=train_gen,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=max(1, int(config.extract_batch_size)),
        shuffle=False,
        num_workers=int(config.num_workers),
        pin_memory=(device.type == "cuda"),
    )
    test_loader = (
        DataLoader(
            test_ds,
            batch_size=max(1, int(config.extract_batch_size)),
            shuffle=False,
            num_workers=int(config.num_workers),
            pin_memory=(device.type == "cuda"),
        )
        if test_rows
        else None
    )

    model = build_encoder(
        backbone_name=config.backbone,
        num_classes=2,
        dropout=float(config.dropout),
        pretrained=bool(config.pretrained),
    ).to(device)
    model.input_size = int(config.input_size)

    class_weights = _compute_inverse_frequency_weights([r["label"] for r in train_rows], device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=float(config.label_smoothing))
    optimizer, scheduler = _build_initial_optimizer_and_scheduler(model, config)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    best_val_auc = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    patience_counter = 0
    history: List[Dict[str, Any]] = []
    ckpt_path = fold_dir / "best_model.pth"

    for epoch in range(1, int(config.epochs) + 1):
        started = time.perf_counter()
        if config.freeze_epochs > 0 and epoch == int(config.freeze_epochs) + 1:
            model.set_backbone_requires_grad(True)
            backbone_params, head_params = model.param_groups()
            optimizer = AdamW(
                [
                    {"params": backbone_params, "lr": float(config.lr_backbone), "weight_decay": float(config.weight_decay)},
                    {"params": head_params, "lr": float(config.lr_head), "weight_decay": float(config.weight_decay)},
                ]
            )
            scheduler = CosineAnnealingLR(optimizer, T_max=max(1, int(config.epochs) - epoch + 1))

        use_mixup = bool(
            config.mixup_alpha > 0.0 and epoch <= float(config.epochs) * float(config.mixup_epoch_fraction)
        )
        train_loss, train_acc = _train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler,
            device,
            use_amp=use_amp,
            mixup_alpha=float(config.mixup_alpha),
            use_mixup=use_mixup,
        )
        val_metrics = _evaluate_loader(
            model,
            val_loader,
            criterion,
            device,
            use_amp=use_amp,
            threshold=float(config.threshold),
        )
        scheduler.step()

        elapsed = time.perf_counter() - started
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_accuracy": train_acc,
                "val_loss": val_metrics["loss"],
                "val_auroc": val_metrics["auroc"],
                "val_accuracy": val_metrics["accuracy"],
                "elapsed_seconds": elapsed,
            }
        )

        val_auc = float(val_metrics["auroc"])
        val_loss = float(val_metrics["loss"])
        improved = (best_epoch == 0) or (val_auc > best_val_auc) or (
            val_auc == best_val_auc and val_loss < best_val_loss
        )
        if improved:
            best_val_auc = val_auc
            best_val_loss = val_loss
            best_epoch = epoch
            patience_counter = 0
            save_clean_checkpoint(
                ckpt_path,
                model=model,
                metadata={
                    "stage": "stage1_encoder",
                    "fold_id": int(fold_id),
                    "epoch": int(epoch),
                    "val_auc": float(best_val_auc),
                    "backbone": str(config.backbone),
                    "input_size": int(config.input_size),
                    "dropout": float(config.dropout),
                    "seed": int(config.seed),
                },
                inference_only=True,
            )
        else:
            patience_counter += 1
            if patience_counter >= int(config.patience):
                break

    # Reload best weights for strict FP32 evaluation and feature export.
    best_model, _ = load_encoder_checkpoint(
        ckpt_path, device=device, backbone_name=config.backbone, eval_mode=True, freeze=True
    )

    val_final = _evaluate_loader(
        best_model, val_loader, criterion, device, use_amp=False, threshold=float(config.threshold)
    )
    test_final = (
        _evaluate_loader(
            best_model, test_loader, criterion, device, use_amp=False, threshold=float(config.threshold)
        )
        if test_loader is not None
        else None
    )

    export_info = extract_encoder_features(
        best_model,
        fold_rows,
        input_size=int(config.input_size),
        device=device,
        batch_size=int(config.extract_batch_size),
        num_workers=int(config.num_workers),
        npz_path=fold_dir / "features.npz",
        csv_path=fold_dir / "image_predictions.csv",
        fold_id=int(fold_id),
    )

    fold_result: Dict[str, Any] = {
        "fold": int(fold_id),
        "backbone": str(config.backbone),
        "input_size": int(config.input_size),
        "best_epoch": int(best_epoch),
        "best_val_auroc": float(best_val_auc),
        "n_train_images": len(train_rows),
        "n_val_images": len(val_rows),
        "n_test_images": len(test_rows),
        "embedding_dim": export_info["embedding_dim"],
        "feature_dim": export_info["feature_dim"],
        "val_metrics": val_final,
        "test_metrics": test_final,
        "checkpoint": ckpt_path.name,
        "features_npz": "features.npz",
        "image_predictions_csv": "image_predictions.csv",
        "history": history,
    }
    save_json(fold_dir / "metrics.json", fold_result)
    fold_result["_oof_image_rows"] = [r for r in export_info["rows"] if r["split"] == "test"]
    return fold_result


def _summarize_per_fold(fold_results: Sequence[Mapping[str, Any]], key: str) -> Dict[str, Dict[str, float]]:
    valid = [r[key] for r in fold_results if r.get(key) is not None]
    if not valid:
        return {}
    metric_names = [m for m, v in valid[0].items() if isinstance(v, (int, float)) and m != "threshold"]
    summary: Dict[str, Dict[str, float]] = {}
    for metric in metric_names:
        vals = np.asarray([float(item[metric]) for item in valid], dtype=np.float64)
        summary[metric] = {
            "mean": float(vals.mean()),
            "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
        }
    return summary


def train_stage1_cv(
    manifest_rows: Sequence[Mapping[str, Any]],
    split_assignments: Mapping[int, Mapping[str, str]],
    output_dir: Union[str, Path],
    config: Stage1Config,
    *,
    folds: Optional[Sequence[int]] = None,
    base_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run multi-fold Stage-1 encoder training and write OOF image predictions & summary."""
    out_root = ensure_dir(output_dir)
    selected_folds = sorted(int(f) for f in (folds if folds is not None else split_assignments.keys()))

    fold_results: List[Dict[str, Any]] = []
    oof_rows: List[Dict[str, Any]] = []
    for fold_id in selected_folds:
        res = train_stage1_fold(
            manifest_rows,
            split_assignments,
            fold_id=fold_id,
            output_dir=out_root,
            config=config,
            base_dir=base_dir,
        )
        oof_rows.extend(res.pop("_oof_image_rows", []))
        fold_results.append(res)

    if oof_rows:
        oof_csv = out_root / "oof_image_predictions.csv"
        fieldnames = ["patient_id", "label", "fold", "split", "image_key", "prob_ce_raw"]
        with oof_csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
            writer.writeheader()
            writer.writerows(oof_rows)

    summary: Dict[str, Any] = {
        "stage": "stage1_encoder",
        "config": asdict(config),
        "folds_run": selected_folds,
        "per_fold_val_mean_sd": _summarize_per_fold(fold_results, "val_metrics"),
        "per_fold_test_mean_sd": _summarize_per_fold(fold_results, "test_metrics"),
        "folds": [{k: v for k, v in r.items() if k != "history"} for r in fold_results],
    }
    save_json(out_root / "stage1_cv_summary.json", summary)
    return summary
