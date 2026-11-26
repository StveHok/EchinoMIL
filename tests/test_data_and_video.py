"""Unit tests for deterministic ROI preprocessing, deduplication, CV splits, and video sampling."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
import torch
from PIL import Image

from echinomil.data.datasets import ImageManifestDataset, PatientBagDataset, collate_patient_bags
from echinomil.data.dedup import (
    compute_dhash,
    compute_phash,
    deduplicate_manifest,
    hamming_distance,
    screen_cross_patient_near_duplicates,
    sha256_array,
    sha256_file,
)
from echinomil.data.roi import (
    crop_ultrasound_roi,
    estimate_roi_box,
    get_eval_transform,
    get_train_transform,
    preprocess_image_file,
)
from echinomil.data.splits import (
    build_leakage_units,
    build_patient_entities,
    generate_cv_splits,
    load_fold_assignments,
    summarize_splits,
    validate_cv_splits,
    write_splits_csv,
)
from echinomil.data.synthetic import generate_synthetic_ultrasound_frame
from echinomil.data.video import (
    build_candidate_groups,
    centered_order,
    count_video_frames_sequentially,
    read_frames_sequentially,
    sample_video_budgets,
    sample_video_frames,
    verify_sequential_vs_seek,
)


def _write_mp4(path: Path, frames_bgr: list[np.ndarray], fps: float = 15.0) -> Path:
    h, w = frames_bgr[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
    assert writer.isOpened(), f"Failed to open VideoWriter for {path}"
    try:
        for frame in frames_bgr:
            writer.write(frame)
    finally:
        writer.release()
    return path


class TestROIPreprocessing:
    def test_roi_crop_is_deterministic_and_strips_margins(self, synthetic_rgb_frame: np.ndarray) -> None:
        crop_a, meta_a = crop_ultrasound_roi(synthetic_rgb_frame, input_size=224, return_meta=True)
        crop_b, meta_b = crop_ultrasound_roi(synthetic_rgb_frame, input_size=224, return_meta=True)

        assert meta_a["roi_status"] == "roi"
        assert meta_a["roi_box"] == meta_b["roi_box"]
        assert crop_a.size == (224, 224)
        assert np.array_equal(np.asarray(crop_a), np.asarray(crop_b))

        h, w = synthetic_rgb_frame.shape[:2]
        x1, y1, x2, y2 = meta_a["roi_box"]
        assert x1 >= int(w * 0.14)
        assert x2 <= int(w * (1.0 - 0.14))
        assert y1 >= int(h * 0.06)
        assert y2 <= int(h * (1.0 - 0.02))

    def test_roi_bgr_flag_and_fallback_safe_window(self, synthetic_rgb_frame: np.ndarray) -> None:
        bgr = synthetic_rgb_frame[..., ::-1].copy()
        crop_rgb = crop_ultrasound_roi(synthetic_rgb_frame, input_size=224)
        crop_bgr = crop_ultrasound_roi(bgr, input_size=224, bgr_input=True)
        assert np.array_equal(np.asarray(crop_rgb), np.asarray(crop_bgr))

        dark_image = np.full((240, 320, 3), 5, dtype=np.uint8)
        x1, y1, x2, y2, status = estimate_roi_box(dark_image)
        assert status == "fallback_safe_window"
        assert (x1, y1, x2, y2) == (int(320 * 0.14), int(240 * 0.06), int(320 * 0.86), int(240 * 0.98))

    def test_preprocess_image_file_and_transforms(
        self,
        synthetic_rgb_frame: np.ndarray,
        tmp_path: Path,
    ) -> None:
        src = tmp_path / "raw.png"
        dst = tmp_path / "roi_384.png"
        Image.fromarray(synthetic_rgb_frame, mode="RGB").save(src)

        result = preprocess_image_file(src, dst, input_size=384)
        assert dst.is_file()
        assert result["cropped_size"] == (384, 384)

        with Image.open(dst) as im:
            eval_tf = get_eval_transform(224)
            train_tf = get_train_transform(224)
            t1 = eval_tf(im)
            t2 = eval_tf(im)
            t_train = train_tf(im)

        assert t1.shape == (3, 224, 224)
        assert t1.dtype == torch.float32
        assert torch.equal(t1, t2)
        assert t_train.shape == (3, 224, 224)


class TestDeduplication:
    def test_sha256_and_exact_manifest_dedup(self, synthetic_rgb_frame: np.ndarray, tmp_path: Path) -> None:
        p1 = tmp_path / "img1.png"
        p2 = tmp_path / "img2_dup.png"
        p3 = tmp_path / "img3_diff.png"
        Image.fromarray(synthetic_rgb_frame).save(p1)
        Image.fromarray(synthetic_rgb_frame).save(p2)

        modified = synthetic_rgb_frame.copy()
        modified[120, 160] = 255 - modified[120, 160]
        Image.fromarray(modified).save(p3)

        assert sha256_file(p1) == sha256_file(p2)
        assert sha256_file(p1) != sha256_file(p3)
        assert sha256_array(synthetic_rgb_frame) != sha256_array(modified)

        rows = [
            {"patient_id": "P001", "label": "CE", "image_path": str(p1)},
            {"patient_id": "P002", "label": "CE", "image_path": str(p2)},
            {"patient_id": "P003", "label": "AE", "image_path": str(p3)},
        ]
        deduped, report, summary = deduplicate_manifest(rows)
        assert summary["input_rows"] == 3
        assert summary["output_rows"] == 2
        assert summary["dropped_rows"] == 1
        assert summary["cross_patient_exact_duplicate_groups"] == 1
        assert len(deduped) == 2
        assert sum(1 for r in report if r["action"] == "drop") == 1

    def test_dhash_phash_near_duplicate_screening(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(7)
        base = generate_synthetic_ultrasound_frame(rng, label=0, width=240, height=180)
        # Mild brightness perturbation -> near-duplicate
        near = np.clip(base.astype(np.int16) + 2, 0, 255).astype(np.uint8)
        # Distinct pattern -> non-duplicate
        distinct = generate_synthetic_ultrasound_frame(np.random.default_rng(999), label=1, width=240, height=180)
        distinct = np.flipud(distinct)

        p_a = tmp_path / "a.png"
        p_b = tmp_path / "b.png"
        p_c = tmp_path / "c.png"
        Image.fromarray(base).save(p_a)
        Image.fromarray(near).save(p_b)
        Image.fromarray(distinct).save(p_c)

        assert hamming_distance(compute_dhash(base), compute_dhash(near)) <= 5
        assert hamming_distance(compute_phash(base), compute_phash(near)) <= 6

        rows = [
            {"patient_id": "P001", "label": "AE", "accession_id": "ACC1", "image_path": str(p_a)},
            {"patient_id": "P002", "label": "AE", "accession_id": "ACC1", "image_path": str(p_b)},
            {"patient_id": "P003", "label": "CE", "accession_id": "ACC3", "image_path": str(p_c)},
        ]
        candidates, summary = screen_cross_patient_near_duplicates(rows, dhash_threshold=5, phash_threshold=6)
        assert summary["candidate_frame_pairs"] >= 1
        pair_ids = {(c["left_patient_id"], c["right_patient_id"]) for c in candidates}
        assert ("P001", "P002") in pair_ids
        matching = [c for c in candidates if {c["left_patient_id"], c["right_patient_id"]} == {"P001", "P002"}]
        assert matching[0]["same_accession"] is True


class TestLeakageFreeSplits:
    def test_five_fold_splits_preserve_shared_accession_units(self, synthetic_cohort: dict[str, Any], tmp_path: Path) -> None:
        manifest_path = Path(synthetic_cohort["static_manifest"])
        with manifest_path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))

        split_rows = generate_cv_splits(rows, num_folds=5, inner_val_ratio=0.15, seed=44)
        entities = build_patient_entities(rows)
        validate_cv_splits(split_rows, entities, num_folds=5)

        out_csv = tmp_path / "cv_splits.csv"
        write_splits_csv(out_csv, split_rows)
        assignments = load_fold_assignments(out_csv, num_folds=5)
        summary = summarize_splits(split_rows)

        assert len(assignments) == 5
        assert len(summary["folds"]) == 5

        # SYN_P001 and SYN_P003 share ACC_SHARED_001 -> must ALWAYS be in the exact same split
        for fold_id in range(5):
            assert assignments[fold_id]["SYN_P001"] == assignments[fold_id]["SYN_P003"]
            split_counts = defaultdict(int)
            for sp in assignments[fold_id].values():
                split_counts[sp] += 1
            assert split_counts["train"] > 0
            assert split_counts["val"] > 0
            assert split_counts["test"] > 0

        # Every patient appears in test exactly once across the 5 folds
        for pid in entities:
            n_test = sum(assignments[f][pid] == "test" for f in range(5))
            assert n_test == 1

        # Integer 0/1 labels from load_image_manifest() also split cleanly
        from echinomil.data.datasets import load_image_manifest

        loaded_rows = load_image_manifest(manifest_path, require_labels=True)
        assert any(r["label"] == 0 for r in loaded_rows)
        int_splits = generate_cv_splits(loaded_rows, num_folds=5, inner_val_ratio=0.15, seed=44)
        assert len(int_splits) == len(split_rows)

    def test_transitive_shared_accession_chain_is_indivisible(self) -> None:
        rows = []
        # Create 15 AE and 15 CE patients; tie A00-A01 via ACC_X and A01-A02 via ACC_Y
        for i in range(15):
            pid = f"AE_{i:02d}"
            accs = [f"ACC_AE_{i:02d}"]
            if i == 0:
                accs = ["ACC_X"]
            elif i == 1:
                accs = ["ACC_X", "ACC_Y"]
            elif i == 2:
                accs = ["ACC_Y"]
            for j, acc in enumerate(accs):
                rows.append({
                    "patient_id": pid,
                    "label": "AE",
                    "image_path": f"{pid}_{j}.png",
                    "accession_id": acc,
                    "acquisition_batch": "B1",
                })
        for i in range(15):
            pid = f"CE_{i:02d}"
            rows.append({
                "patient_id": pid,
                "label": "CE",
                "image_path": f"{pid}_0.png",
                "accession_id": f"ACC_CE_{i:02d}",
                "acquisition_batch": "B1",
            })

        entities = build_patient_entities(rows)
        units = build_leakage_units(entities)
        chain_units = [u for u in units if "AE_00" in u["patient_ids"]]
        assert len(chain_units) == 1
        assert set(chain_units[0]["patient_ids"]) == {"AE_00", "AE_01", "AE_02"}

        split_rows = generate_cv_splits(rows, num_folds=5, inner_val_ratio=0.15, seed=44)
        for fold_id in range(5):
            fold_map = {r["patient_id"]: r["split"] for r in split_rows if int(r["outer_fold"]) == fold_id}
            assert fold_map["AE_00"] == fold_map["AE_01"] == fold_map["AE_02"]

        # Corrupting a non-test split within a shared-accession component must raise ValueError
        corrupted = [dict(r) for r in split_rows]
        non_test_fold = next(
            int(r["outer_fold"]) for r in corrupted if r["patient_id"] == "AE_00" and r["split"] != "test"
        )
        for r in corrupted:
            if int(r["outer_fold"]) == non_test_fold and r["patient_id"] == "AE_00":
                r["split"] = "val" if r["split"] == "train" else "train"
        with pytest.raises(ValueError, match="Leakage component"):
            validate_cv_splits(corrupted, entities, num_folds=5)


class TestSequentialVideoSampling:
    def test_centered_order_and_candidate_groups(self) -> None:
        assert centered_order([0, 1, 2, 3]) == [1, 2, 0, 3]

        groups_8 = build_candidate_groups(total_frames=80, budget=8)
        assert len(groups_8) == 8
        assert all(len(g) == 4 for g in groups_8)

        groups_16 = build_candidate_groups(total_frames=128, budget=16)
        assert len(groups_16) == 16
        assert all(len(g) == 4 for g in groups_16)

        phase_neg = build_candidate_groups(total_frames=80, budget=8, phase=-0.25)
        phase_pos = build_candidate_groups(total_frames=80, budget=8, phase=0.25)
        assert [g[0] for g in phase_neg] != [g[0] for g in phase_pos]

    def test_budgets_1_2_4_subset_of_8_and_independent_16(self, synthetic_cohort: dict[str, Any]) -> None:
        video_manifest = Path(synthetic_cohort["video_manifest"])
        cohort_dir = Path(synthetic_cohort["output_dir"])
        with video_manifest.open("r", encoding="utf-8", newline="") as handle:
            first_video = cohort_dir / next(csv.DictReader(handle))["video_path"]

        meta = count_video_frames_sequentially(first_video)
        assert meta["technical_status"] == "ok"
        assert meta["frame_count"] == 36

        verify = verify_sequential_vs_seek(first_video, [0, 10, 20, 30])
        assert verify["frames_checked"] == 4

        multi = sample_video_budgets(first_video, budgets=(1, 2, 4, 8, 16), input_size=224)
        idx_8 = [f["global_frame_index"] for f in multi[8]["frames"]]
        assert 1 <= len(idx_8) <= 8
        for bud in (1, 2, 4):
            idx_sub = [f["global_frame_index"] for f in multi[bud]["frames"]]
            assert len(idx_sub) == min(bud, len(idx_8))
            assert set(idx_sub).issubset(set(idx_8))
            assert all(im.size == (224, 224) for im in multi[bud]["images"])

        assert 1 <= multi[16]["n_selected"] <= 16
        assert all(f["grayscale_std"] >= 5.0 for f in multi[16]["frames"])

        # Independent single-budget call matches multi-budget pass exactly
        single_8 = sample_video_frames(first_video, budget=8, input_size=224)
        assert [f["global_frame_index"] for f in single_8["frames"]] == idx_8

    def test_low_sd_and_near_duplicate_frame_filtering(self, tmp_path: Path) -> None:
        # 1) All-dark video -> every candidate fails ROI grayscale SD >= 5.0
        dark_frames = [np.full((180, 240, 3), 4, dtype=np.uint8) for _ in range(32)]
        dark_mp4 = _write_mp4(tmp_path / "dark.mp4", dark_frames)
        dark_res = sample_video_frames(dark_mp4, budget=8, input_size=224)
        assert dark_res["status"] == "no_usable_frames"
        assert dark_res["n_selected"] == 0
        assert dark_res["counts"]["quality_failure"] > 0

        # 2) Frozen video repeating the exact same frame -> near-duplicate filter keeps only 1 frame
        rng = np.random.default_rng(77)
        one_rgb = generate_synthetic_ultrasound_frame(rng, label=0, width=240, height=180)
        one_bgr = cv2.cvtColor(one_rgb, cv2.COLOR_RGB2BGR)
        frozen_mp4 = _write_mp4(tmp_path / "frozen.mp4", [one_bgr.copy() for _ in range(32)])
        frozen_res = sample_video_frames(frozen_mp4, budget=8, input_size=224)
        assert frozen_res["n_selected"] == 1
        assert frozen_res["status"] == "underfill"
        assert frozen_res["counts"]["duplicate_rejection"] > 0

        # 3) Multi-clip concatenation reads sequentially across clips
        rng2 = np.random.default_rng(88)
        clip2_frames = [
            cv2.cvtColor(
                generate_synthetic_ultrasound_frame(rng2, label=1, width=240, height=180, frame_shift_x=float(i * 2 - 16)),
                cv2.COLOR_RGB2BGR,
            )
            for i in range(16)
        ]
        clip2_mp4 = _write_mp4(tmp_path / "clip2.mp4", clip2_frames)
        raw_map, meta_list, failures = read_frames_sequentially([frozen_mp4, clip2_mp4], [0, 31, 32, 47])
        assert not failures
        assert len(meta_list) == 2
        assert set(raw_map.keys()) == {(0, 0), (0, 31), (1, 0), (1, 15)}


class TestDatasets:
    def test_image_and_patient_bag_datasets(self, synthetic_cohort: dict[str, Any]) -> None:
        manifest_path = Path(synthetic_cohort["static_manifest"])
        img_ds = ImageManifestDataset(manifest_path, apply_roi=True)
        assert len(img_ds) == synthetic_cohort["n_static_images"]
        sample = img_ds[0]
        assert sample["image"].shape == (3, 224, 224)
        assert sample["label"] in (0, 1)

        bag_ds = PatientBagDataset(manifest_path, apply_roi=True)
        assert len(bag_ds) == synthetic_cohort["n_patients"]
        collated = collate_patient_bags([bag_ds[0], bag_ds[1]])
        assert len(collated) == 2
        assert collated[0]["images"].ndim == 4
        assert collated[0]["images"].shape[1:] == (3, 224, 224)
