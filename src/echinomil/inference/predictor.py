"""Calibrated patient-level inference engine for static ultrasound and cine sweeps.

Supports single-fold and 5-fold calibrated ensemble inference on:
1. A directory or list of static ultrasound images (with optional deterministic ROI crop)
2. One or more ultrasound sweep video files (sequential decoding + 1/2/4/8/16-frame
   deterministic sampling + deterministic ROI crop)
3. Batch cohort CSV manifests (static or video)

Runs strictly in FP32 with TF32 disabled by default, processes one full patient
bag at a time (batch size 1 per patient), applies each fold's inner-validation
scalar temperature to that fold's patient logits, averages the calibrated CE
probabilities across folds, and classifies at the fixed threshold ``0.5``
(AE=0, CE=1).
"""

from __future__ import annotations

import csv
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image
import torch
import torch.nn as nn

from echinomil.calibration.temperature import (
    DEFAULT_THRESHOLD,
    load_temperatures,
    softmax_with_temperature,
)
from echinomil.data.roi import crop_ultrasound_roi, get_eval_transform
from echinomil.data.video import sample_video_frames
from echinomil.models.checkpoint import FoldModel, load_fold_models
from echinomil.models.encoders import EchinoEncoder
from echinomil.utils import configure_strict_fp32, get_device, parse_label


SUPPORTED_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _normalize_fold_entry(
    entry: Any,
    fallback_fold_id: int,
    fallback_temperature: float,
    device: torch.device,
) -> Dict[str, Any]:
    """Normalize FoldModel dataclass/object or dict into a uniform fold record."""
    if isinstance(entry, Mapping):
        encoder = entry["encoder"]
        aggregator = entry["aggregator"]
        fold_id = int(entry.get("fold_id", fallback_fold_id))
        temperature = float(entry.get("temperature", fallback_temperature))
        backbone_name = str(entry.get("backbone_name", entry.get("backbone", getattr(encoder, "backbone_name", "swin_t"))))
        input_size = int(entry.get("input_size", getattr(encoder, "input_size", 224)))
        aggregator_method = str(entry.get("aggregator_method", "gated_attention"))
    else:
        encoder = entry.encoder
        aggregator = entry.aggregator
        fold_id = int(getattr(entry, "fold_id", fallback_fold_id))
        temperature = float(getattr(entry, "temperature", fallback_temperature))
        backbone_name = str(getattr(entry, "backbone_name", getattr(encoder, "backbone_name", "swin_t")))
        input_size = int(getattr(entry, "input_size", getattr(encoder, "input_size", 224)))
        aggregator_method = str(getattr(entry, "aggregator_method", "gated_attention"))

    encoder = encoder.to(device).eval()
    aggregator = aggregator.to(device).eval()
    for p in encoder.parameters():
        p.requires_grad_(False)
    for p in aggregator.parameters():
        p.requires_grad_(False)

    return {
        "fold_id": fold_id,
        "encoder": encoder,
        "aggregator": aggregator,
        "temperature": temperature,
        "backbone_name": backbone_name,
        "input_size": input_size,
        "aggregator_method": aggregator_method,
    }


def _collect_image_paths(source: Union[str, Path, Sequence[Union[str, Path]]]) -> List[Path]:
    if isinstance(source, (str, Path)):
        path = Path(source)
        if path.is_dir():
            paths = sorted(
                p for p in path.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES
            )
            if not paths:
                raise FileNotFoundError(f"No supported ultrasound images found in directory: {path}")
            return paths
        if path.is_file():
            return [path]
        raise FileNotFoundError(f"Static image path not found: {path}")
    paths = [Path(p) for p in source]
    if not paths:
        raise ValueError("Static image list is empty.")
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(f"Static image file not found: {p}")
    return paths


def _image_to_rgb_pil(item: Union[str, Path, Image.Image, np.ndarray]) -> Image.Image:
    if isinstance(item, (str, Path)):
        with Image.open(item) as img:
            return img.convert("RGB")
    if isinstance(item, Image.Image):
        return item.convert("RGB")
    arr = np.asarray(item)
    if arr.ndim == 2:
        return Image.fromarray(arr.astype(np.uint8), mode="L").convert("RGB")
    if arr.ndim == 3 and arr.shape[2] == 3:
        return Image.fromarray(np.ascontiguousarray(arr, dtype=np.uint8), mode="RGB")
    raise ValueError(f"Unsupported image input shape: {arr.shape}")


def _crop_rgb_pil(image: Image.Image, apply_roi: bool) -> Image.Image:
    if not apply_roi:
        return image
    cropped = crop_ultrasound_roi(image)
    if isinstance(cropped, tuple):
        cropped = cropped[0]
    return cropped.convert("RGB")


class EchinoMILPredictor:
    """Single-fold or 5-fold calibrated patient-level EchinoMIL predictor.

    Args:
        fold_models: Sequence of loaded fold models (``FoldModel`` objects returned by
            ``echinomil.models.checkpoint.load_fold_models`` or dicts with ``encoder``,
            ``aggregator``, and optional ``temperature``, ``fold_id``, ``input_size``).
        temperatures: Optional mapping, sequence, or JSON path of per-fold scalar
            temperatures ``T_k > 0``. Overrides temperatures attached to ``fold_models``
            when explicitly supplied.
        device: Target PyTorch device (``"auto"``, ``"cpu"``, ``"cuda"``).
        strict_fp32: If True, disables TF32 and enforces strict FP32 matmul.
        threshold: Fixed classification threshold (default ``0.5``; CE if ``>= 0.5``).
        max_frames_per_forward: Optional frame chunk size for Stage-1 encoder
            forwarding on large bags (``None`` processes the full patient bag at once).
    """

    def __init__(
        self,
        fold_models: Sequence[FoldModel | Mapping[str, Any]],
        temperatures: Optional[Union[str, Path, Mapping[Any, Any], Sequence[float]]] = None,
        *,
        device: Union[str, torch.device] = "auto",
        strict_fp32: bool = True,
        threshold: float = DEFAULT_THRESHOLD,
        max_frames_per_forward: Optional[int] = None,
    ) -> None:
        if not fold_models:
            raise ValueError("EchinoMILPredictor requires at least one fold model.")

        self.device = get_device(device)
        self.strict_fp32 = bool(strict_fp32)
        self.threshold = float(threshold)
        self.max_frames_per_forward = max_frames_per_forward

        if self.strict_fp32:
            configure_strict_fp32(disable_tf32=True)

        temp_override: Optional[Dict[int, float]] = None
        if temperatures is not None:
            temp_override = load_temperatures(temperatures)

        self.folds: List[Dict[str, Any]] = []
        for idx, raw_entry in enumerate(fold_models):
            fid = (
                int(raw_entry.get("fold_id", idx))
                if isinstance(raw_entry, Mapping)
                else int(getattr(raw_entry, "fold_id", idx))
            )
            entry = _normalize_fold_entry(
                raw_entry,
                fallback_fold_id=fid,
                fallback_temperature=1.0,
                device=self.device,
            )
            if temp_override is not None:
                if entry["fold_id"] in temp_override:
                    entry["temperature"] = float(temp_override[entry["fold_id"]])
                elif idx in temp_override:
                    entry["temperature"] = float(temp_override[idx])
                else:
                    raise KeyError(f"Temperature not provided for fold {entry['fold_id']}.")
            self.folds.append(entry)

        self.input_size = int(self.folds[0]["input_size"])
        self._transforms: Dict[int, Any] = {
            int(f["input_size"]): get_eval_transform(int(f["input_size"])) for f in self.folds
        }

    @classmethod
    def from_checkpoints(
        cls,
        encoder_dir: Union[str, Path],
        aggregator_dir: Union[str, Path],
        *,
        temperatures: Optional[Union[str, Path, Mapping[Any, Any], Sequence[float]]] = None,
        folds: Optional[Sequence[int]] = None,
        device: Union[str, torch.device] = "auto",
        strict_fp32: bool = True,
        threshold: float = DEFAULT_THRESHOLD,
        max_frames_per_forward: Optional[int] = None,
    ) -> "EchinoMILPredictor":
        """Load 1-fold or 5-fold encoder + aggregator checkpoints and build predictor."""
        dev = get_device(device)
        if strict_fp32:
            configure_strict_fp32(disable_tf32=True)
        loaded = load_fold_models(
            encoder_source=encoder_dir,
            aggregator_source=aggregator_dir,
            temperatures=temperatures,
            folds=folds,
            device=dev,
        )
        return cls(
            fold_models=loaded,
            temperatures=temperatures,
            device=dev,
            strict_fp32=strict_fp32,
            threshold=threshold,
            max_frames_per_forward=max_frames_per_forward,
        )

    @classmethod
    def from_checkpoint_dir(
        cls,
        checkpoint_dir: Union[str, Path],
        *,
        temperatures: Optional[Union[str, Path, Mapping[Any, Any], Sequence[float]]] = None,
        folds: Optional[Sequence[int]] = None,
        device: Union[str, torch.device] = "auto",
        strict_fp32: bool = True,
        threshold: float = DEFAULT_THRESHOLD,
        max_frames_per_forward: Optional[int] = None,
    ) -> "EchinoMILPredictor":
        """Load predictor from a unified directory containing ``encoders/`` and ``aggregators/``."""
        root = Path(checkpoint_dir)
        encoder_dir = root / "encoders" if (root / "encoders").is_dir() else root
        aggregator_dir = root / "aggregators" if (root / "aggregators").is_dir() else root
        if temperatures is None:
            for candidate in (root / "temperatures.json", aggregator_dir / "temperatures.json"):
                if candidate.is_file():
                    temperatures = candidate
                    break
        return cls.from_checkpoints(
            encoder_dir=encoder_dir,
            aggregator_dir=aggregator_dir,
            temperatures=temperatures,
            folds=folds,
            device=device,
            strict_fp32=strict_fp32,
            threshold=threshold,
            max_frames_per_forward=max_frames_per_forward,
        )

    def _encode_tensor_bag(
        self,
        encoder: EchinoEncoder,
        images_tensor: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        n = images_tensor.shape[0]
        chunk = n if not self.max_frames_per_forward else max(1, int(self.max_frames_per_forward))
        embs = []
        probs = []
        for start in range(0, n, chunk):
            batch = images_tensor[start : start + chunk].to(self.device, dtype=torch.float32)
            out = encoder.extract_instance_outputs(batch, include_image_prob=True)
            embs.append(out["embedding"].float())
            probs.append(out["ce_prob"].float())
        return torch.cat(embs, dim=0), torch.cat(probs, dim=0)

    @torch.inference_mode()
    def predict_tensor_bag(
        self,
        images_tensor: torch.Tensor,
        *,
        frame_ids: Optional[Sequence[str]] = None,
        patient_id: str = "PATIENT",
    ) -> Dict[str, Any]:
        """Run calibrated patient-level inference on a pre-transformed ``(N, 3, H, W)`` bag tensor."""
        if images_tensor.ndim != 4 or images_tensor.shape[0] < 1:
            raise ValueError(f"Expected non-empty 4-D tensor (N, 3, H, W), got {tuple(images_tensor.shape)}.")

        started = time.perf_counter()
        n_frames = int(images_tensor.shape[0])
        resolved_frame_ids = (
            [str(x) for x in frame_ids]
            if frame_ids is not None
            else [f"frame_{i:03d}" for i in range(n_frames)]
        )
        if len(resolved_frame_ids) != n_frames:
            raise ValueError("frame_ids length must match images_tensor batch size.")

        fold_probs_raw: List[float] = []
        fold_probs_cal: List[float] = []
        fold_logits_out: List[List[float]] = []
        fold_temps: List[float] = []
        per_fold_attn: List[List[float]] = []
        per_fold_frame_probs: List[np.ndarray] = []

        for fold in self.folds:
            emb, frame_probs = self._encode_tensor_bag(fold["encoder"], images_tensor)
            bag_features = torch.cat([emb, frame_probs[:, None]], dim=1)

            out = fold["aggregator"](bag_features)
            if isinstance(out, tuple) and len(out) == 2:
                logits, attn = out
            else:
                logits = out
                attn = torch.full((n_frames,), 1.0 / n_frames, dtype=torch.float32, device=bag_features.device)
            if logits.ndim == 2 and logits.shape[0] == 1:
                logits = logits.squeeze(0)
            if attn is None:
                attn = torch.full((n_frames,), 1.0 / n_frames, dtype=torch.float32, device=bag_features.device)
            elif attn.ndim == 2 and attn.shape[0] == 1:
                attn = attn.squeeze(0)

            logits_np = logits.detach().float().cpu().numpy().astype(np.float64)
            attn_np = attn.detach().float().cpu().numpy().astype(np.float64)

            temp = float(fold["temperature"])
            p_raw = float(softmax_with_temperature(logits_np, 1.0)[1])
            p_cal = float(softmax_with_temperature(logits_np, temp)[1])

            fold_probs_raw.append(p_raw)
            fold_probs_cal.append(p_cal)
            fold_logits_out.append([float(logits_np[0]), float(logits_np[1])])
            fold_temps.append(temp)
            per_fold_attn.append([float(w) for w in attn_np])
            per_fold_frame_probs.append(frame_probs.detach().float().cpu().numpy().astype(np.float64))

        prob_ce_raw = float(np.mean(fold_probs_raw))
        prob_ce = float(np.mean(fold_probs_cal))
        fold_sd = float(np.std(fold_probs_cal, ddof=1)) if len(fold_probs_cal) > 1 else 0.0
        mean_attn = np.mean(np.asarray(per_fold_attn, dtype=np.float64), axis=0)
        attn_sum = float(mean_attn.sum())
        if attn_sum > 0.0:
            mean_attn = mean_attn / attn_sum
        mean_frame_probs = np.mean(np.stack(per_fold_frame_probs, axis=0), axis=0)

        pred_label = int(prob_ce >= self.threshold)
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        return {
            "patient_id": str(patient_id),
            "n_images": n_frames,
            "prob_ce_raw": prob_ce_raw,
            "prob_ce": prob_ce,
            "prob_ae": float(1.0 - prob_ce),
            "pred_label": pred_label,
            "pred_class": "CE" if pred_label == 1 else "AE",
            "threshold": self.threshold,
            "fold_ids": [int(f["fold_id"]) for f in self.folds],
            "fold_probs_raw": fold_probs_raw,
            "fold_probs_calibrated": fold_probs_cal,
            "fold_logits": fold_logits_out,
            "fold_temperatures": fold_temps,
            "fold_prob_sd": fold_sd,
            "attention_weights": [float(w) for w in mean_attn],
            "per_fold_attention_weights": per_fold_attn,
            "frame_probs_raw": [float(p) for p in mean_frame_probs],
            "frame_ids": resolved_frame_ids,
            "elapsed_ms": float(elapsed_ms),
        }

    def predict_static_images(
        self,
        images: Union[str, Path, Sequence[Union[str, Path, Image.Image, np.ndarray]]],
        *,
        apply_roi: bool = True,
        patient_id: str = "PATIENT",
    ) -> Dict[str, Any]:
        """Run calibrated prediction on a folder/list of static ultrasound images."""
        frame_ids: List[str] = []
        pil_images: List[Image.Image] = []

        if isinstance(images, (str, Path)):
            paths = _collect_image_paths(images)
            for p in paths:
                frame_ids.append(p.name)
                pil_images.append(_crop_rgb_pil(_image_to_rgb_pil(p), apply_roi=apply_roi))
        else:
            items = list(images)
            if not items:
                raise ValueError("images sequence is empty.")
            for idx, item in enumerate(items):
                frame_ids.append(Path(item).name if isinstance(item, (str, Path)) else f"image_{idx:03d}")
                pil_images.append(_crop_rgb_pil(_image_to_rgb_pil(item), apply_roi=apply_roi))

        transform = self._transforms[self.input_size]
        tensor_bag = torch.stack([transform(img) for img in pil_images], dim=0)
        result = self.predict_tensor_bag(tensor_bag, frame_ids=frame_ids, patient_id=patient_id)
        result["modality"] = "static"
        result["apply_roi"] = bool(apply_roi)
        return result

    def predict_videos(
        self,
        video_paths: Union[str, Path, Sequence[Union[str, Path]]],
        *,
        budget: int = 8,
        phase: Optional[float] = None,
        min_grayscale_std: float = 5.0,
        patient_id: str = "PATIENT",
    ) -> Dict[str, Any]:
        """Sequentially decode video sweep(s), deterministically sample ROI frames, and predict."""
        if isinstance(video_paths, (str, Path)):
            paths = [Path(video_paths)]
        else:
            paths = [Path(p) for p in video_paths]
        if not paths:
            raise ValueError("video_paths must contain at least one video file.")
        for p in paths:
            if not p.is_file():
                raise FileNotFoundError(f"Video file not found: {p}")

        sampled = sample_video_frames(
            paths,
            budget=int(budget),
            phase=phase,
            input_size=self.input_size,
            min_grayscale_std=float(min_grayscale_std),
        )
        selected_frames = sampled["frames"]
        if not selected_frames:
            raise RuntimeError(
                f"Video sampling produced zero usable frames for patient {patient_id!r} "
                f"(status={sampled.get('status')})."
            )

        transform = self._transforms[self.input_size]
        tensors = []
        frame_ids = []
        frame_indices = []
        for idx, item in enumerate(selected_frames):
            pil_img = _image_to_rgb_pil(item["image"])
            tensors.append(transform(pil_img))
            global_idx = int(item["global_frame_index"])
            frame_indices.append(global_idx)
            frame_ids.append(f"rank{idx:02d}_frame{global_idx:05d}")

        tensor_bag = torch.stack(tensors, dim=0)
        result = self.predict_tensor_bag(tensor_bag, frame_ids=frame_ids, patient_id=patient_id)
        result["modality"] = "video"
        result["budget"] = int(budget)
        result["phase"] = phase
        result["sampling_status"] = str(sampled["status"])
        result["total_decoded_frames"] = int(sampled["total_decoded_frames"])
        result["global_frame_indices"] = frame_indices
        return result

    def predict_manifest(
        self,
        manifest_csv: Union[str, Path],
        *,
        modality: str = "static",
        apply_roi: bool = True,
        budget: int = 8,
        phase: Optional[float] = None,
        base_dir: Optional[Union[str, Path]] = None,
        output_csv: Optional[Union[str, Path]] = None,
        attention_csv: Optional[Union[str, Path]] = None,
    ) -> List[Dict[str, Any]]:
        """Run batch cohort prediction from a de-identified static or video CSV manifest."""
        manifest_path = Path(manifest_csv)
        root = Path(base_dir) if base_dir is not None else manifest_path.parent
        with manifest_path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            raise ValueError(f"Empty manifest: {manifest_path}")

        grouped: Dict[str, List[Dict[str, str]]] = defaultdict(list)
        for row in rows:
            pid = str(row["patient_id"]).strip()
            grouped[pid].append(row)

        results: List[Dict[str, Any]] = []
        csv_rows: List[Dict[str, Any]] = []
        attn_rows: List[Dict[str, Any]] = []

        for pid in sorted(grouped):
            p_rows = grouped[pid]
            raw_label = p_rows[0].get("label", "")
            label_int = parse_label(raw_label) if str(raw_label).strip() != "" else ""

            if modality == "static":
                p_rows.sort(key=lambda r: str(r.get("image_key") or Path(r.get("roi_path") or r["image_path"]).name))
                paths = []
                for r in p_rows:
                    raw_p = Path(str(r.get("roi_path") or r["image_path"]))
                    paths.append(raw_p if raw_p.is_absolute() else (root / raw_p).resolve())
                pred = self.predict_static_images(paths, apply_roi=apply_roi, patient_id=pid)
            elif modality == "video":
                p_rows.sort(key=lambda r: int(r.get("clip_order", 0) or 0))
                vpaths = []
                for r in p_rows:
                    for part in str(r["video_path"]).split(";"):
                        part = part.strip()
                        if not part:
                            continue
                        raw_p = Path(part)
                        vpaths.append(raw_p if raw_p.is_absolute() else (root / raw_p).resolve())
                pred = self.predict_videos(
                    vpaths,
                    budget=budget,
                    phase=phase,
                    patient_id=pid,
                )
            else:
                raise ValueError(f"Unsupported modality {modality!r}. Expected 'static' or 'video'.")

            if label_int != "":
                pred["label"] = int(label_int)
            results.append(pred)

            csv_row: Dict[str, Any] = {
                "patient_id": pid,
                "label": label_int,
                "fold": "ensemble" if len(self.folds) > 1 else self.folds[0]["fold_id"],
                "n_images": pred["n_images"],
                "prob_ce_raw": pred["prob_ce_raw"],
                "prob_ce": pred["prob_ce"],
                "fold_prob_sd": pred["fold_prob_sd"],
                "pred_label": pred["pred_label"],
                "pred_class": pred["pred_class"],
            }
            for fid, fp in zip(pred["fold_ids"], pred["fold_probs_calibrated"]):
                csv_row[f"fold_{fid}_prob_ce"] = fp
            csv_rows.append(csv_row)

            for rank_idx, (frame_id, w, fp_raw) in enumerate(
                zip(pred["frame_ids"], pred["attention_weights"], pred["frame_probs_raw"])
            ):
                attn_rows.append(
                    {
                        "patient_id": pid,
                        "label": label_int,
                        "frame_index": rank_idx,
                        "frame_id": frame_id,
                        "frame_prob_ce_raw": fp_raw,
                        "attention_weight": w,
                    }
                )

        if output_csv is not None and csv_rows:
            out_path = Path(output_csv)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with out_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0].keys()), lineterminator="\n")
                writer.writeheader()
                writer.writerows(csv_rows)

        if attention_csv is not None and attn_rows:
            attn_path = Path(attention_csv)
            attn_path.parent.mkdir(parents=True, exist_ok=True)
            with attn_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(attn_rows[0].keys()), lineterminator="\n")
                writer.writeheader()
                writer.writerows(attn_rows)

        return results
