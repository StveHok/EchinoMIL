"""Exact SHA-256 deduplication and cross-patient perceptual near-duplicate screening."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image


_DCT_MATRIX: np.ndarray | None = None


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute hex SHA-256 digest of a file on disk."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_array(array: np.ndarray) -> str:
    """Compute hex SHA-256 digest of a contiguous NumPy array buffer."""
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _get_dct_matrix() -> np.ndarray:
    global _DCT_MATRIX
    if _DCT_MATRIX is None:
        size = 32
        row_indices = np.arange(size, dtype=np.float64)[:, None]
        col_indices = np.arange(size, dtype=np.float64)[None, :]
        matrix = np.cos(np.pi * (2.0 * col_indices + 1.0) * row_indices / (2.0 * size))
        matrix[0, :] *= np.sqrt(1.0 / size)
        matrix[1:, :] *= np.sqrt(2.0 / size)
        _DCT_MATRIX = matrix
    return _DCT_MATRIX


def _bits_to_int(bits: np.ndarray) -> int:
    value = 0
    for bit in bits:
        value = (value << 1) | int(bool(bit))
    return value


def _to_grayscale_pil(image: Image.Image | np.ndarray) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("L")
    arr = np.asarray(image)
    if arr.ndim == 2:
        return Image.fromarray(arr.astype(np.uint8), mode="L")
    if arr.ndim == 3 and arr.shape[2] >= 3:
        return Image.fromarray(np.ascontiguousarray(arr[..., :3], dtype=np.uint8), mode="RGB").convert("L")
    raise ValueError(f"Unsupported image shape for perceptual hashing: {arr.shape}")


def compute_dhash(image: Image.Image | np.ndarray) -> int:
    """Compute 64-bit difference hash (dHash) on a 9x8 Lanczos-resized grayscale image."""
    gray = _to_grayscale_pil(image).resize((9, 8), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.int16)
    bits = pixels[:, 1:] > pixels[:, :-1]
    return _bits_to_int(bits.ravel())


def compute_phash(image: Image.Image | np.ndarray) -> int:
    """Compute 63-bit DCT perceptual hash (pHash) on a 32x32 Lanczos-resized grayscale image."""
    gray = _to_grayscale_pil(image).resize((32, 32), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.float64)
    dct_matrix = _get_dct_matrix()
    coefficients = dct_matrix @ pixels @ dct_matrix.T
    low_frequency = coefficients[:8, :8].ravel()
    comparison_values = low_frequency[1:]
    median = float(np.median(comparison_values))
    return _bits_to_int(comparison_values > median)


def hamming_distance(left_hash: int, right_hash: int) -> int:
    """Compute Hamming distance between two integer perceptual hashes."""
    return int(left_hash ^ right_hash).bit_count()


def _resolve_image_path(path_value: str | Path, base_dir: str | Path | None) -> Path:
    path = Path(str(path_value))
    if path.is_absolute() or base_dir is None:
        return path
    return Path(base_dir) / path


def deduplicate_manifest(
    rows: Sequence[dict[str, Any]],
    *,
    base_dir: str | Path | None = None,
    path_col: str = "image_path",
    patient_col: str = "patient_id",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Deduplicate manifest rows by exact file-level SHA-256 digest.

    Retains one deterministic canonical row per SHA-256 hash and records all
    kept/dropped decisions in an audit report.
    """
    enriched: list[dict[str, Any]] = []
    buckets: dict[str, list[int]] = defaultdict(list)

    for idx, row in enumerate(rows):
        item = dict(row)
        resolved = _resolve_image_path(item[path_col], base_dir)
        digest = sha256_file(resolved)
        item["sha256"] = digest
        enriched.append(item)
        buckets[digest].append(idx)

    keep_indices: set[int] = set()
    report_rows: list[dict[str, Any]] = []
    cross_patient_exact_dups = 0

    for digest, indices in sorted(buckets.items()):
        sorted_indices = sorted(
            indices,
            key=lambda i: (
                str(enriched[i].get("split", "")),
                str(enriched[i].get("label", "")),
                str(enriched[i].get(patient_col, "")),
                str(enriched[i].get(path_col, "")),
            ),
        )
        patients_in_bucket = {str(enriched[i].get(patient_col, "")) for i in sorted_indices}
        if len(patients_in_bucket) > 1:
            cross_patient_exact_dups += 1

        keep_idx = sorted_indices[0]
        keep_indices.add(keep_idx)
        for i in sorted_indices:
            report_rows.append({
                "sha256": digest,
                "group_count": len(sorted_indices),
                "action": "keep" if i == keep_idx else "drop",
                "kept_image_path": str(enriched[keep_idx].get(path_col, "")),
                "patient_id": str(enriched[i].get(patient_col, "")),
                "label": str(enriched[i].get("label", "")),
                "image_path": str(enriched[i].get(path_col, "")),
            })

    deduped_rows = [enriched[i] for i in range(len(enriched)) if i in keep_indices]
    deduped_rows.sort(
        key=lambda r: (
            str(r.get("split", "")),
            str(r.get("label", "")),
            str(r.get(patient_col, "")),
            str(r.get(path_col, "")),
        )
    )

    duplicate_groups = sum(1 for indices in buckets.values() if len(indices) > 1)
    summary = {
        "input_rows": len(enriched),
        "output_rows": len(deduped_rows),
        "dropped_rows": len(enriched) - len(deduped_rows),
        "duplicate_hash_groups": duplicate_groups,
        "cross_patient_exact_duplicate_groups": cross_patient_exact_dups,
    }
    return deduped_rows, report_rows, summary


def screen_cross_patient_near_duplicates(
    rows: Sequence[dict[str, Any]],
    *,
    base_dir: str | Path | None = None,
    path_col: str = "image_path",
    patient_col: str = "patient_id",
    accession_col: str = "accession_id",
    dhash_threshold: int = 5,
    phash_threshold: int = 6,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Screen image pairs across distinct patients using dHash and pHash thresholds.

    Flags cross-patient pairs satisfying BOTH ``dhash_distance <= dhash_threshold``
    and ``phash_distance <= phash_threshold`` (default 5 and 6).
    """
    hashed: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        resolved = _resolve_image_path(row[path_col], base_dir)
        with Image.open(resolved) as im:
            dhash_val = compute_dhash(im)
            phash_val = compute_phash(im)
        hashed.append({
            "row_index": idx,
            "patient_id": str(row.get(patient_col, "")),
            "label": str(row.get("label", "")),
            "accession_id": str(row.get(accession_col, "")),
            "image_path": str(row.get(path_col, "")),
            "dhash": dhash_val,
            "phash": phash_val,
        })

    candidates: list[dict[str, Any]] = []
    for i, left in enumerate(hashed):
        for j in range(i + 1, len(hashed)):
            right = hashed[j]
            if left["patient_id"] == right["patient_id"]:
                continue
            d_dist = hamming_distance(left["dhash"], right["dhash"])
            if d_dist > dhash_threshold:
                continue
            p_dist = hamming_distance(left["phash"], right["phash"])
            if p_dist > phash_threshold:
                continue
            same_accession = bool(left["accession_id"]) and left["accession_id"] == right["accession_id"]
            candidates.append({
                "left_patient_id": left["patient_id"],
                "right_patient_id": right["patient_id"],
                "left_label": left["label"],
                "right_label": right["label"],
                "left_accession_id": left["accession_id"],
                "right_accession_id": right["accession_id"],
                "left_image_path": left["image_path"],
                "right_image_path": right["image_path"],
                "dhash_distance": d_dist,
                "phash_distance": p_dist,
                "same_accession": same_accession,
            })

    candidates.sort(
        key=lambda r: (
            r["dhash_distance"],
            r["phash_distance"],
            r["left_patient_id"],
            r["right_patient_id"],
            r["left_image_path"],
            r["right_image_path"],
        )
    )
    patient_pairs = {
        tuple(sorted((c["left_patient_id"], c["right_patient_id"])))
        for c in candidates
    }
    summary = {
        "frames_hashed": len(hashed),
        "dhash_threshold": int(dhash_threshold),
        "phash_threshold": int(phash_threshold),
        "candidate_frame_pairs": len(candidates),
        "candidate_patient_pairs": len(patient_pairs),
        "same_accession_frame_pairs": sum(1 for c in candidates if c["same_accession"]),
        "different_label_frame_pairs": sum(1 for c in candidates if c["left_label"] != c["right_label"]),
    }
    return candidates, summary
