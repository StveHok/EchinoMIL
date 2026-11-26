"""Sequential video decoding and deterministic label/model-free frame sampling."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
from PIL import Image

from echinomil.data.dedup import compute_dhash, compute_phash, hamming_distance, sha256_array
from echinomil.data.roi import estimate_roi_box


DEFAULT_VIDEO_BUDGET = 8
CANDIDATE_MULTIPLIER = 4
MIN_GRAYSCALE_STD = 5.0
DUPLICATE_DHASH_MAX = 2
DUPLICATE_PHASH_MAX = 4
DEFAULT_INPUT_SIZE = 224
SUPPORTED_BUDGETS = (1, 2, 4, 8, 16)
PHASE_OFFSETS = (-0.25, 0.0, 0.25)


def deterministic_positions(total_frames: int, count: int) -> list[int]:
    """Return ``count`` equally spaced deterministic frame indices over ``[0, total_frames - 1]``."""
    total_frames = int(total_frames)
    count = min(int(count), total_frames)
    if total_frames <= 0 or count <= 0:
        return []
    if count == 1:
        return [(total_frames - 1) // 2]
    return [round(index * (total_frames - 1) / (count - 1)) for index in range(count)]


def centered_order(items: Sequence[int]) -> list[int]:
    """Order candidate indices from group center outward (e.g., [1, 2, 0, 3] for length 4)."""
    if not items:
        return []
    middle = (len(items) - 1) / 2.0
    return [
        item
        for _, item in sorted(
            enumerate(items),
            key=lambda pair: (abs(pair[0] - middle), pair[0]),
        )
    ]


def budget_subset_indices(n_frames: int, budget: int | str) -> list[int]:
    """Deterministically subset ``n_frames`` chronologically ordered frames to ``budget``."""
    n_frames = int(n_frames)
    if str(budget).strip().lower() == "all":
        return list(range(n_frames))
    return deterministic_positions(n_frames, min(int(budget), n_frames))


def temporal_window_targets(total_frames: int, k: int, phase: float = 0.0) -> list[int]:
    """Compute phase-shifted target indices inside ``k`` equal temporal windows."""
    total_frames = int(total_frames)
    k = int(k)
    phase = float(phase)
    if total_frames <= 0 or k <= 0:
        return []
    if not -0.5 < phase < 0.5:
        raise ValueError("phase must lie strictly inside (-0.5, 0.5).")
    n_windows = min(k, total_frames)
    targets: list[int] = []
    for index in range(n_windows):
        start = int(math.floor(index * total_frames / n_windows))
        stop = max(start + 1, int(math.floor((index + 1) * total_frames / n_windows)))
        coordinate = start + (0.5 + phase) * (stop - start)
        targets.append(min(total_frames - 1, max(0, int(math.floor(coordinate)))))
    return targets


def build_candidate_groups(
    total_frames: int,
    budget: int = DEFAULT_VIDEO_BUDGET,
    *,
    candidate_multiplier: int = CANDIDATE_MULTIPLIER,
    phase: float | None = None,
) -> list[list[int]]:
    """Build ordered candidate index groups for deterministic video frame selection.

    - When ``phase is None`` (primary protocol): computes ``budget * candidate_multiplier``
      equally spaced positions, splits into ``budget`` temporal groups, and orders each
      group center-outward (``[1, 2, 0, 3]`` for 4 candidates per group).
    - When ``phase`` is provided (e.g., ``-0.25, 0.0, +0.25``): divides the sequence into
      ``budget`` equal windows and orders up to ``candidate_multiplier`` candidates per
      window by distance to the phase-shifted window target.
    """
    total_frames = int(total_frames)
    budget = int(budget)
    candidate_multiplier = int(candidate_multiplier)
    if total_frames <= 0 or budget <= 0 or candidate_multiplier <= 0:
        return []

    if phase is None:
        positions = deterministic_positions(total_frames, budget * candidate_multiplier)
        strata = np.array_split(np.asarray(positions, dtype=np.int64), budget)
        return [centered_order([int(v) for v in stratum]) for stratum in strata if len(stratum) > 0]

    n_windows = min(budget, total_frames)
    targets = temporal_window_targets(total_frames, n_windows, phase=float(phase))
    groups: list[list[int]] = []
    for idx, target in enumerate(targets):
        start = int(math.floor(idx * total_frames / n_windows))
        stop = max(start + 1, int(math.floor((idx + 1) * total_frames / n_windows)))
        count = min(candidate_multiplier, stop - start)
        candidates = sorted(
            {
                min(stop - 1, start + int(round(val)))
                for val in np.linspace(0, max(0, stop - start - 1), count)
            },
            key=lambda val: (abs(val - target), val),
        )
        groups.append(candidates)
    return groups


def count_video_frames_sequentially(video_path: str | Path) -> dict[str, Any]:
    """Count exact decodable frames by sequential reading from frame 0 (no seeking)."""
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        return {
            "video_path": str(path),
            "frame_count": 0,
            "header_frame_count": 0,
            "fps": 0.0,
            "width": 0,
            "height": 0,
            "technical_status": "decode_failure",
        }

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    header_count = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
    width = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0))
    height = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0))
    count = 0
    while True:
        ok, frame = cap.read()
        if not ok or frame is None or not frame.size:
            break
        if count == 0:
            height, width = int(frame.shape[0]), int(frame.shape[1])
        count += 1
    cap.release()

    return {
        "video_path": str(path),
        "frame_count": count,
        "header_frame_count": header_count,
        "fps": fps if fps > 0 else 25.0,
        "width": width,
        "height": height,
        "technical_status": "ok" if count > 0 else "decode_failure",
    }


def map_global_position(global_position: int, clip_frame_counts: Sequence[int]) -> tuple[int, int]:
    """Map a global concatenated-clip frame index to ``(clip_index, local_frame_index)``."""
    offset = 0
    for clip_idx, count in enumerate(clip_frame_counts):
        count = int(count)
        if global_position < offset + count:
            return clip_idx, int(global_position - offset)
        offset += count
    raise IndexError(f"Global frame position {global_position} exceeds total frames {offset}.")


def read_frames_sequentially(
    video_paths: Sequence[str | Path],
    global_positions: Sequence[int],
    *,
    clip_metadata: Sequence[dict[str, Any]] | None = None,
) -> tuple[dict[tuple[int, int], np.ndarray], list[dict[str, Any]], list[dict[str, Any]]]:
    """Decode requested frame indices sequentially from frame 0 across concatenated clips.

    Avoids ``CAP_PROP_POS_FRAMES`` random seeking to prevent codec keyframe drift.
    Returns ``(decoded_bgr_frames, clip_metadata, decode_failures)``.
    """
    paths = [Path(p) for p in video_paths]
    if clip_metadata is None:
        meta_list = [count_video_frames_sequentially(p) for p in paths]
    else:
        meta_list = [dict(m) for m in clip_metadata]

    counts = [int(m["frame_count"]) for m in meta_list]
    requests: dict[int, set[int]] = defaultdict(set)
    for pos in global_positions:
        clip_idx, local_idx = map_global_position(int(pos), counts)
        requests[clip_idx].add(local_idx)

    cached: dict[tuple[int, int], np.ndarray] = {}
    failures: list[dict[str, Any]] = []

    for clip_idx, path in enumerate(paths):
        wanted = requests.get(clip_idx)
        if not wanted:
            continue
        cap = cv2.VideoCapture(str(path))
        try:
            max_idx = max(wanted)
            for frame_idx in range(max_idx + 1):
                ok, frame = cap.read()
                if not ok or frame is None or not frame.size:
                    failures.append({"clip_index": clip_idx, "video_path": str(path), "failed_at": frame_idx})
                    break
                if frame_idx in wanted:
                    cached[(clip_idx, frame_idx)] = frame
        finally:
            cap.release()

    return cached, meta_list, failures


def verify_sequential_vs_seek(
    video_path: str | Path,
    frame_indices: Sequence[int],
) -> dict[str, Any]:
    """Compare sequential decoding vs ``CAP_PROP_POS_FRAMES`` seeking on target frame indices."""
    path = Path(video_path)
    indices = sorted({int(i) for i in frame_indices if int(i) >= 0})
    if not indices:
        return {
            "video_path": str(path),
            "frames_checked": 0,
            "exact_match": True,
            "max_abs_pixel_diff": 0,
            "per_frame": [],
        }

    seq_frames, _, _ = read_frames_sequentially([path], indices)
    cap = cv2.VideoCapture(str(path))
    per_frame: list[dict[str, Any]] = []
    max_diff = 0
    try:
        for idx in indices:
            seq = seq_frames.get((0, idx))
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, sought = cap.read()
            if seq is None or not ok or sought is None or seq.shape != sought.shape:
                per_frame.append({"frame_index": idx, "exact_match": False, "max_abs_pixel_diff": None})
                max_diff = max(max_diff, 255)
                continue
            diff = int(np.max(np.abs(seq.astype(np.int16) - sought.astype(np.int16))))
            max_diff = max(max_diff, diff)
            per_frame.append({"frame_index": idx, "exact_match": diff == 0, "max_abs_pixel_diff": diff})
    finally:
        cap.release()

    exact = all(item["exact_match"] for item in per_frame)
    return {
        "video_path": str(path),
        "frames_checked": len(per_frame),
        "exact_match": exact,
        "max_abs_pixel_diff": max_diff,
        "per_frame": per_frame,
    }


def _prepare_candidate(
    raw_bgr: np.ndarray,
    clip_idx: int,
    clip_meta: dict[str, Any],
    frame_index: int,
    global_frame_index: int,
    *,
    input_size: int,
    min_grayscale_std: float,
    roi_kwargs: dict[str, Any],
) -> dict[str, Any] | None:
    pil_rgb = Image.fromarray(cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB))
    try:
        x1, y1, x2, y2, roi_status = estimate_roi_box(pil_rgb, **roi_kwargs)
        roi = pil_rgb.crop((x1, y1, x2, y2))
        grayscale_std = float(np.asarray(roi.convert("L"), dtype=np.float32).std())
    except Exception:
        return None
    if roi.width <= 0 or roi.height <= 0 or grayscale_std < min_grayscale_std:
        return None
    derived = roi.resize((int(input_size), int(input_size)), Image.Resampling.BILINEAR)
    dhash_val = compute_dhash(derived)
    phash_val = compute_phash(derived)
    fps = max(float(clip_meta.get("fps", 25.0)), 1e-12)
    return {
        "clip_index": clip_idx,
        "video_path": str(clip_meta.get("video_path", "")),
        "frame_index": int(frame_index),
        "global_frame_index": int(global_frame_index),
        "timestamp_seconds": float(frame_index) / fps,
        "image": derived,
        "raw_pixel_sha256": sha256_array(raw_bgr),
        "roi_box": f"{x1},{y1},{x2},{y2}",
        "roi_status": roi_status,
        "grayscale_std": grayscale_std,
        "dhash_value": dhash_val,
        "phash_value": phash_val,
        "dhash_hex": f"{dhash_val:016x}",
        "phash_hex": f"{phash_val:016x}",
    }


def _select_from_groups(
    groups: Sequence[Sequence[int]],
    clip_metadata: Sequence[dict[str, Any]],
    raw_frames: dict[tuple[int, int], np.ndarray],
    *,
    input_size: int,
    min_grayscale_std: float,
    duplicate_dhash_max: int,
    duplicate_phash_max: int,
    roi_kwargs: dict[str, Any],
    prepared_cache: dict[tuple[int, int], dict[str, Any] | None] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    clip_counts = [int(m["frame_count"]) for m in clip_metadata]
    prepared = {} if prepared_cache is None else prepared_cache
    selected: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()

    for group in groups:
        accepted = False
        for global_idx in group:
            clip_idx, local_idx = map_global_position(int(global_idx), clip_counts)
            key = (clip_idx, local_idx)
            if key not in raw_frames:
                counts["decode_failure"] += 1
                continue
            if key not in prepared:
                prepared[key] = _prepare_candidate(
                    raw_frames[key],
                    clip_idx,
                    clip_metadata[clip_idx],
                    local_idx,
                    int(global_idx),
                    input_size=input_size,
                    min_grayscale_std=min_grayscale_std,
                    roi_kwargs=roi_kwargs,
                )
            item = prepared[key]
            if item is None:
                counts["quality_failure"] += 1
                continue
            is_dup = any(
                hamming_distance(item["dhash_value"], prev["dhash_value"]) <= duplicate_dhash_max
                and hamming_distance(item["phash_value"], prev["phash_value"]) <= duplicate_phash_max
                for prev in selected
            )
            if is_dup:
                counts["duplicate_rejection"] += 1
                continue
            selected.append(item)
            accepted = True
            break
        if not accepted:
            counts["empty_stratum"] += 1

    selected.sort(key=lambda row: (row["global_frame_index"], row["clip_index"]))
    ranked: list[dict[str, Any]] = []
    for rank, item in enumerate(selected, start=1):
        entry = dict(item)
        entry["selection_rank"] = rank
        ranked.append(entry)

    counts_dict = {
        "decode_failure": int(counts["decode_failure"]),
        "quality_failure": int(counts["quality_failure"]),
        "duplicate_rejection": int(counts["duplicate_rejection"]),
        "empty_stratum": int(counts["empty_stratum"]),
    }
    return ranked, counts_dict


def _normalize_video_paths(video_paths: str | Path | Sequence[str | Path]) -> list[Path]:
    if isinstance(video_paths, (str, Path)):
        return [Path(video_paths)]
    return [Path(p) for p in video_paths]


def sample_video_frames(
    video_paths: str | Path | Sequence[str | Path],
    *,
    budget: int = DEFAULT_VIDEO_BUDGET,
    candidate_multiplier: int = CANDIDATE_MULTIPLIER,
    phase: float | None = None,
    subset_from_primary: bool = True,
    input_size: int = DEFAULT_INPUT_SIZE,
    min_grayscale_std: float = MIN_GRAYSCALE_STD,
    duplicate_dhash_max: int = DUPLICATE_DHASH_MAX,
    duplicate_phash_max: int = DUPLICATE_PHASH_MAX,
    roi_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministically sample ROI-cropped frames from one or more patient video clips.

    Matches the manuscript protocol:
    - Primary 8-frame budget: 32 equally spaced candidates across concatenated clips,
      partitioned into 8 groups of 4 ordered ``[1, 2, 0, 3]``; rejects frames with ROI
      grayscale SD < 5.0 or near-duplicates (``dHash <= 2`` and ``pHash <= 4``).
    - 1-, 2-, 4-frame budgets (when ``phase is None`` and ``subset_from_primary=True``):
      deterministic equally spaced subsets of the primary 8-frame set.
    - 16-frame budget: independent sampling from 64 candidates in 16 groups of 4.
    - Optional ``phase`` in ``(-0.5, 0.5)`` (e.g., ``-0.25, 0.0, +0.25``): phase-shifted
      temporal window sampling.
    """
    paths = _normalize_video_paths(video_paths)
    budget = int(budget)
    if budget <= 0:
        raise ValueError("budget must be positive.")
    if not paths:
        return {
            "frames": [],
            "images": [],
            "status": "no_video",
            "budget": budget,
            "n_selected": 0,
            "total_decoded_frames": 0,
            "counts": {
                "decode_failure": 0,
                "quality_failure": 0,
                "duplicate_rejection": 0,
                "empty_stratum": 0,
            },
            "clip_metadata": [],
        }

    clip_meta = [count_video_frames_sequentially(p) for p in paths]
    good_pairs = [(p, m) for p, m in zip(paths, clip_meta) if m["technical_status"] == "ok"]
    if not good_pairs:
        return {
            "frames": [],
            "images": [],
            "status": "technical_failure",
            "budget": budget,
            "n_selected": 0,
            "total_decoded_frames": 0,
            "counts": {
                "decode_failure": 0,
                "quality_failure": 0,
                "duplicate_rejection": 0,
                "empty_stratum": 0,
            },
            "clip_metadata": clip_meta,
        }

    good_paths = [p for p, _ in good_pairs]
    good_meta = [m for _, m in good_pairs]
    total_frames = sum(int(m["frame_count"]) for m in good_meta)
    effective_roi_kwargs = dict(roi_kwargs or {})

    use_subset = phase is None and subset_from_primary and budget in {1, 2, 4}
    sampling_budget = DEFAULT_VIDEO_BUDGET if use_subset else budget
    groups = build_candidate_groups(
        total_frames,
        budget=sampling_budget,
        candidate_multiplier=candidate_multiplier,
        phase=phase,
    )
    needed_positions = sorted({pos for group in groups for pos in group})
    raw_frames, _, _ = read_frames_sequentially(good_paths, needed_positions, clip_metadata=good_meta)

    selected, counts = _select_from_groups(
        groups,
        good_meta,
        raw_frames,
        input_size=input_size,
        min_grayscale_std=min_grayscale_std,
        duplicate_dhash_max=duplicate_dhash_max,
        duplicate_phash_max=duplicate_phash_max,
        roi_kwargs=effective_roi_kwargs,
    )

    if use_subset and selected:
        sub_indices = budget_subset_indices(len(selected), budget)
        subset_ranked: list[dict[str, Any]] = []
        for rank, orig_idx in enumerate(sub_indices, start=1):
            entry = dict(selected[orig_idx])
            entry["selection_rank"] = rank
            subset_ranked.append(entry)
        selected = subset_ranked

    if not selected:
        status = "no_usable_frames"
    elif len(selected) < budget:
        status = "underfill"
    else:
        status = "ok"

    return {
        "frames": selected,
        "images": [row["image"] for row in selected],
        "status": status,
        "budget": budget,
        "phase": phase,
        "n_selected": len(selected),
        "total_decoded_frames": total_frames,
        "counts": counts,
        "clip_metadata": clip_meta,
    }


def sample_video_budgets(
    video_paths: str | Path | Sequence[str | Path],
    *,
    budgets: Sequence[int] = SUPPORTED_BUDGETS,
    candidate_multiplier: int = CANDIDATE_MULTIPLIER,
    input_size: int = DEFAULT_INPUT_SIZE,
    min_grayscale_std: float = MIN_GRAYSCALE_STD,
    duplicate_dhash_max: int = DUPLICATE_DHASH_MAX,
    duplicate_phash_max: int = DUPLICATE_PHASH_MAX,
    roi_kwargs: dict[str, Any] | None = None,
) -> dict[int, dict[str, Any]]:
    """Sample multiple frame budgets (e.g., 1, 2, 4, 8, 16) in a single sequential pass."""
    paths = _normalize_video_paths(video_paths)
    requested = [int(b) for b in budgets]
    if not paths:
        return {
            b: sample_video_frames([], budget=b)
            for b in requested
        }

    clip_meta = [count_video_frames_sequentially(p) for p in paths]
    good_pairs = [(p, m) for p, m in zip(paths, clip_meta) if m["technical_status"] == "ok"]
    if not good_pairs:
        return {
            b: {
                "frames": [],
                "images": [],
                "status": "technical_failure",
                "budget": b,
                "phase": None,
                "n_selected": 0,
                "total_decoded_frames": 0,
                "counts": {
                    "decode_failure": 0,
                    "quality_failure": 0,
                    "duplicate_rejection": 0,
                    "empty_stratum": 0,
                },
                "clip_metadata": clip_meta,
            }
            for b in requested
        }

    good_paths = [p for p, _ in good_pairs]
    good_meta = [m for _, m in good_pairs]
    total_frames = sum(int(m["frame_count"]) for m in good_meta)
    effective_roi_kwargs = dict(roi_kwargs or {})

    needs_primary = any(b in {1, 2, 4, 8} for b in requested)
    direct_budgets = sorted({b for b in requested if b not in {1, 2, 4, 8}})
    group_map: dict[int, list[list[int]]] = {}
    if needs_primary:
        group_map[8] = build_candidate_groups(
            total_frames, budget=8, candidate_multiplier=candidate_multiplier, phase=None
        )
    for b in direct_budgets:
        group_map[b] = build_candidate_groups(
            total_frames, budget=b, candidate_multiplier=candidate_multiplier, phase=None
        )

    needed_positions = sorted({pos for groups in group_map.values() for group in groups for pos in group})
    raw_frames, _, _ = read_frames_sequentially(good_paths, needed_positions, clip_metadata=good_meta)
    prepared_cache: dict[tuple[int, int], dict[str, Any] | None] = {}

    results: dict[int, dict[str, Any]] = {}
    primary_selected: list[dict[str, Any]] = []
    primary_counts: dict[str, int] = {
        "decode_failure": 0,
        "quality_failure": 0,
        "duplicate_rejection": 0,
        "empty_stratum": 0,
    }
    if needs_primary:
        primary_selected, primary_counts = _select_from_groups(
            group_map[8],
            good_meta,
            raw_frames,
            input_size=input_size,
            min_grayscale_std=min_grayscale_std,
            duplicate_dhash_max=duplicate_dhash_max,
            duplicate_phash_max=duplicate_phash_max,
            roi_kwargs=effective_roi_kwargs,
            prepared_cache=prepared_cache,
        )

    for b in requested:
        if b in {1, 2, 4, 8}:
            if b == 8:
                selected = [dict(row) for row in primary_selected]
            else:
                sub_indices = budget_subset_indices(len(primary_selected), b)
                selected = []
                for rank, orig_idx in enumerate(sub_indices, start=1):
                    entry = dict(primary_selected[orig_idx])
                    entry["selection_rank"] = rank
                    selected.append(entry)
            counts = dict(primary_counts)
        else:
            selected, counts = _select_from_groups(
                group_map[b],
                good_meta,
                raw_frames,
                input_size=input_size,
                min_grayscale_std=min_grayscale_std,
                duplicate_dhash_max=duplicate_dhash_max,
                duplicate_phash_max=duplicate_phash_max,
                roi_kwargs=effective_roi_kwargs,
                prepared_cache=prepared_cache,
            )

        if not selected:
            status = "no_usable_frames"
        elif len(selected) < b:
            status = "underfill"
        else:
            status = "ok"

        results[b] = {
            "frames": selected,
            "images": [row["image"] for row in selected],
            "status": status,
            "budget": b,
            "phase": None,
            "n_selected": len(selected),
            "total_decoded_frames": total_frames,
            "counts": counts,
            "clip_metadata": clip_meta,
        }

    return results
