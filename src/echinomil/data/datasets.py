"""PyTorch datasets and collate functions for image-level and patient-bag MIL."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from echinomil.data.roi import crop_ultrasound_roi, get_eval_transform
from echinomil.utils import label_to_name, parse_label


def _resolve_path(path_value: str | Path, base_dir: str | Path | None) -> Path:
    path = Path(str(path_value))
    if path.is_absolute() or base_dir is None:
        return path
    return Path(base_dir) / path


def load_image_manifest(
    manifest_csv: str | Path,
    *,
    base_dir: str | Path | None = None,
    require_labels: bool = True,
    verify_exists: bool = False,
) -> list[dict[str, Any]]:
    """Load a de-identified image manifest CSV into normalized row dictionaries.

    Required columns: ``patient_id`` (or legacy ``group_id``) and ``image_path``.
    ``label`` (``AE``/``0`` or ``CE``/``1``) is required unless ``require_labels=False``.
    Optional columns: ``accession_id``, ``acquisition_batch``, ``split``.
    """
    csv_path = Path(manifest_csv)
    default_base = csv_path.parent if base_dir is None else Path(base_dir)
    rows: list[dict[str, Any]] = []
    patient_labels: dict[str, int] = {}

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            patient_id = str(row.get("patient_id") or row.get("group_id") or "").strip()
            if not patient_id:
                raise ValueError("Manifest row missing patient_id.")
            raw_path = str(row.get("image_path") or "").strip()
            if not raw_path:
                raise ValueError(f"Manifest row for patient {patient_id} missing image_path.")

            resolved = _resolve_path(raw_path, default_base)
            if not resolved.exists() and base_dir is None:
                alt = Path(raw_path)
                if alt.exists():
                    resolved = alt
            if verify_exists and not resolved.is_file():
                raise FileNotFoundError(f"Image not found: {resolved}")

            raw_label = str(row.get("label") or "").strip()
            if raw_label:
                label_int = parse_label(raw_label)
                prev = patient_labels.setdefault(patient_id, label_int)
                if prev != label_int:
                    raise ValueError(f"Mixed labels within patient {patient_id}.")
                label_str = label_to_name(label_int)
            elif require_labels:
                raise ValueError(f"Manifest row for patient {patient_id} missing label.")
            else:
                label_int = -1
                label_str = ""

            rows.append({
                "patient_id": patient_id,
                "label": label_int,
                "label_name": label_str,
                "image_path": str(resolved),
                "raw_image_path": raw_path,
                "accession_id": str(row.get("accession_id") or "").strip(),
                "acquisition_batch": str(row.get("acquisition_batch") or row.get("cohort") or "default").strip(),
                "split": str(row.get("split") or "").strip().lower(),
            })
    return rows


class ImageManifestDataset(Dataset):
    """Image-level PyTorch Dataset for Stage-1 encoder training and feature extraction."""

    def __init__(
        self,
        rows: Sequence[dict[str, Any]] | str | Path,
        transform: Callable[[Image.Image], Any] | None = None,
        *,
        apply_roi: bool = False,
        roi_kwargs: dict[str, Any] | None = None,
        base_dir: str | Path | None = None,
        require_labels: bool = True,
    ):
        if isinstance(rows, (str, Path)):
            self.rows = load_image_manifest(rows, base_dir=base_dir, require_labels=require_labels)
        else:
            self.rows = []
            for row in rows:
                item = dict(row)
                if "label" in item and not isinstance(item["label"], int):
                    item["label"] = parse_label(item["label"]) if str(item["label"]).strip() else -1
                elif "label" not in item:
                    item["label"] = -1
                item.setdefault("patient_id", str(item.get("group_id", "")))
                if base_dir is not None:
                    item["image_path"] = str(_resolve_path(item["image_path"], base_dir))
                self.rows.append(item)

        self.transform = transform or get_eval_transform(224)
        self.apply_roi = bool(apply_roi)
        self.roi_kwargs = dict(roi_kwargs or {})

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        with Image.open(row["image_path"]) as im:
            rgb = im.convert("RGB")
            if self.apply_roi:
                rgb = crop_ultrasound_roi(rgb, **self.roi_kwargs)
            tensor = self.transform(rgb) if self.transform is not None else rgb
        return {
            "image": tensor,
            "label": int(row["label"]),
            "patient_id": str(row["patient_id"]),
            "image_path": str(row["image_path"]),
        }


class PatientBagDataset(Dataset):
    """Patient-level image bag Dataset (variable number of ultrasound frames per patient)."""

    def __init__(
        self,
        rows: Sequence[dict[str, Any]] | str | Path,
        transform: Callable[[Image.Image], Any] | None = None,
        *,
        split: str | None = None,
        apply_roi: bool = False,
        roi_kwargs: dict[str, Any] | None = None,
        base_dir: str | Path | None = None,
        require_labels: bool = True,
        fixed_probs_by_path: dict[str, float] | None = None,
    ):
        if isinstance(rows, (str, Path)):
            normalized = load_image_manifest(rows, base_dir=base_dir, require_labels=require_labels)
        else:
            normalized = []
            for row in rows:
                item = dict(row)
                item.setdefault("patient_id", str(item.get("group_id", "")))
                if "label" in item and not isinstance(item["label"], int):
                    item["label"] = parse_label(item["label"]) if str(item["label"]).strip() else -1
                elif "label" not in item:
                    item["label"] = -1
                item.setdefault("split", "")
                if base_dir is not None:
                    item["image_path"] = str(_resolve_path(item["image_path"], base_dir))
                normalized.append(item)

        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in normalized:
            if split is not None and str(row.get("split", "")).lower() != split.lower():
                continue
            grouped[str(row["patient_id"])].append(row)

        self.bags: list[dict[str, Any]] = []
        for patient_id in sorted(grouped):
            patient_rows = sorted(grouped[patient_id], key=lambda r: str(r["image_path"]))
            labels = {int(r["label"]) for r in patient_rows}
            if len(labels) > 1:
                raise ValueError(f"Mixed labels inside patient bag {patient_id}.")
            self.bags.append({
                "patient_id": patient_id,
                "label": int(patient_rows[0]["label"]),
                "split": str(patient_rows[0].get("split", "")),
                "rows": patient_rows,
            })

        self.transform = transform or get_eval_transform(224)
        self.apply_roi = bool(apply_roi)
        self.roi_kwargs = dict(roi_kwargs or {})
        self.fixed_probs_by_path = dict(fixed_probs_by_path) if fixed_probs_by_path is not None else None

    def __len__(self) -> int:
        return len(self.bags)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        bag = self.bags[idx]
        images: list[torch.Tensor] = []
        image_paths: list[str] = []
        fixed_probs: list[float] = []

        for row in bag["rows"]:
            path = str(row["image_path"])
            with Image.open(path) as im:
                rgb = im.convert("RGB")
                if self.apply_roi:
                    rgb = crop_ultrasound_roi(rgb, **self.roi_kwargs)
                images.append(self.transform(rgb))
            image_paths.append(path)
            if self.fixed_probs_by_path is not None:
                if path not in self.fixed_probs_by_path:
                    raise KeyError(f"Missing fixed image probability for {path}")
                fixed_probs.append(float(self.fixed_probs_by_path[path]))

        item: dict[str, Any] = {
            "images": torch.stack(images, dim=0),
            "label": int(bag["label"]),
            "patient_id": bag["patient_id"],
            "split": bag["split"],
            "image_paths": image_paths,
        }
        if self.fixed_probs_by_path is not None:
            item["fixed_probs"] = torch.tensor(fixed_probs, dtype=torch.float32)
        return item


class FeatureBagDataset(Dataset):
    """Patient-level pre-extracted feature bag Dataset for Stage-2 MIL training."""

    def __init__(self, bags: Sequence[dict[str, Any]], *, split: str | None = None):
        self.bags = [
            bag
            for bag in bags
            if split is None or str(bag.get("split", "")).lower() == split.lower()
        ]

    @classmethod
    def from_npz(
        cls,
        npz_path: str | Path,
        *,
        include_image_prob: bool = True,
        split: str | None = None,
    ) -> "FeatureBagDataset":
        """Load patient feature bags from a Stage-1 feature export ``.npz`` archive."""
        with np.load(npz_path, allow_pickle=True) as data:
            embeddings = np.asarray(data["embeddings"], dtype=np.float32)
            image_probs = np.asarray(data["ce_probs"], dtype=np.float32)
            labels = np.asarray(data["labels"], dtype=np.int64)
            patient_ids = [str(v) for v in data["patient_ids"]]
            splits = [str(v) for v in data["splits"]] if "splits" in data.files else [""] * len(patient_ids)
            image_paths = (
                [str(v) for v in data["image_paths"]]
                if "image_paths" in data.files
                else [""] * len(patient_ids)
            )

        features = (
            np.concatenate([embeddings, image_probs[:, None]], axis=1).astype(np.float32)
            if include_image_prob
            else embeddings
        )
        grouped: dict[str, dict[str, Any]] = {}
        for i, pid in enumerate(patient_ids):
            bag = grouped.setdefault(
                pid,
                {
                    "patient_id": pid,
                    "label": int(labels[i]),
                    "split": splits[i],
                    "features": [],
                    "image_probs": [],
                    "image_paths": [],
                },
            )
            if bag["label"] != int(labels[i]) or bag["split"] != splits[i]:
                raise ValueError(f"Inconsistent label or split for patient {pid} in {npz_path}")
            bag["features"].append(features[i])
            bag["image_probs"].append(float(image_probs[i]))
            bag["image_paths"].append(image_paths[i])

        bags = [
            {
                "patient_id": pid,
                "label": item["label"],
                "split": item["split"],
                "features": np.stack(item["features"], axis=0).astype(np.float32),
                "image_probs": np.asarray(item["image_probs"], dtype=np.float32),
                "image_paths": item["image_paths"],
            }
            for pid, item in sorted(grouped.items())
        ]
        return cls(bags, split=split)

    def __len__(self) -> int:
        return len(self.bags)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        bag = self.bags[idx]
        return {
            "features": torch.as_tensor(bag["features"], dtype=torch.float32),
            "image_probs": torch.as_tensor(bag["image_probs"], dtype=torch.float32),
            "label": torch.tensor(int(bag["label"]), dtype=torch.long),
            "patient_id": str(bag["patient_id"]),
            "split": str(bag.get("split", "")),
            "image_paths": list(bag.get("image_paths", [])),
        }


def collate_patient_bags(batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Preserve variable-length patient bags as a list of dictionaries."""
    return list(batch)
