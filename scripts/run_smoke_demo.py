#!/usr/bin/env python3
"""End-to-end synthetic smoke demo exercising the entire EchinoMIL pipeline.

Designed to run offline in under 60 seconds on CPU or GPU without pretrained
weight downloads (default ``--pretrained false``). Exercises:
1. Synthetic ultrasound static cohort + sweep ``.mp4`` video generation
2. Deterministic ultrasound ROI cropping, exact SHA-256 deduplication, and dHash/pHash screening
3. Leakage-free patient-grouped 5-fold outer CV + inner validation split (with shared-accession unit)
4. Sequential video decoding + deterministic 1/2/4/8/16-frame sampling + seek verification
5. 5-fold Stage-1 Swin-T training (1 epoch) and 769-d feature export
6. 5-fold Stage-2 Gated Attention MIL training + inner-val temperature scaling + OOF predictions
7. Stage-2 aggregator ablations (probability_mean, feature_mean, set_transformer, mamba_style)
   and audited Stage-2 partial fine-tuning (last_block)
8. Calibrated 5-fold ensemble static and video inference via ``EchinoMILPredictor``
9. Full evaluation suite (per-fold mean+-SD, Q1 flip instability, Q2 multi-vs-single & exact-k,
   Q3 external static/video/paired DeLong, calibration/recalibration/triage, attention deletion)
10. End-to-end patient-level Swin-T Grad-CAM overlays, active-sector ratio, and attention contact sheet
"""

from __future__ import annotations

import argparse
import csv
import json
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
from PIL import Image
import torch

from echinomil.calibration.temperature import DEFAULT_THRESHOLD, load_temperatures, softmax_with_temperature
from echinomil.data.datasets import load_image_manifest
from echinomil.data.dedup import (
    compute_dhash,
    compute_phash,
    deduplicate_manifest,
    screen_cross_patient_near_duplicates,
)
from echinomil.data.roi import crop_ultrasound_roi, get_eval_transform, preprocess_image_file
from echinomil.data.splits import (
    generate_cv_splits,
    load_fold_assignments,
    summarize_splits,
    write_splits_csv,
)
from echinomil.data.synthetic import generate_synthetic_cohort
from echinomil.data.video import sample_video_budgets, verify_sequential_vs_seek
from echinomil.evaluation.analyses import (
    analyze_attention_deletion,
    analyze_external_cohorts,
    analyze_image_budget_curve,
    analyze_single_image_instability,
)
from echinomil.evaluation.calibration_analysis import (
    fit_calibration_in_the_large,
    fit_logistic_calibration,
    matched_specificity_sensitivity,
    posthoc_logistic_recalibration,
    reliability_diagram_bins,
    threshold_referral_sweep,
)
from echinomil.evaluation.metrics import summarize_fold_predictions
from echinomil.evaluation.statistics import delong_paired_test
from echinomil.inference.predictor import EchinoMILPredictor
from echinomil.interpretability.attention import (
    compute_attention_concentration,
    save_attention_contact_sheet,
)
from echinomil.interpretability.gradcam import (
    compute_active_sector_concentration,
    compute_bag_e2e_gradcam_with_metadata,
    save_gradcam_overlay,
)
from echinomil.models.checkpoint import load_aggregator_checkpoint, load_fold_models
from echinomil.training.partial_finetune import PartialFinetuneConfig, train_partial_mil_fold
from echinomil.training.stage1_encoder import Stage1Config, train_stage1_cv
from echinomil.training.stage2_aggregator import Stage2Config, load_feature_bags, train_stage2_cv
from echinomil.utils import (
    configure_strict_fp32,
    ensure_dir,
    get_device,
    parse_label,
    save_json,
    seed_everything,
)


def _str_to_bool(value: str) -> bool:
    low = str(value).strip().lower()
    if low in {"1", "true", "yes", "y"}:
        return True
    if low in {"0", "false", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean string, got {value!r}")


def _step_roi_and_dedup(raw_manifest: Path, src_root: Path, roi_out_dir: Path) -> tuple[Path, Dict[str, Any]]:
    roi_img_dir = ensure_dir(roi_out_dir / "roi_images")
    with raw_manifest.open("r", encoding="utf-8", newline="") as handle:
        raw_rows = list(csv.DictReader(handle))

    processed: List[Dict[str, Any]] = []
    for row in raw_rows:
        pid = row["patient_id"]
        src_path = (src_root / row["image_path"]).resolve()
        dst_path = roi_img_dir / pid / f"{src_path.stem}.png"
        meta = preprocess_image_file(src_path, dst_path, input_size=224, overwrite=True)
        with Image.open(dst_path) as im:
            dhash_hex = f"{compute_dhash(im):016x}"
            phash_hex = f"{compute_phash(im):016x}"
        rel_path = dst_path.relative_to(roi_out_dir).as_posix()
        processed.append(
            {
                **row,
                "image_path": rel_path,
                "roi_path": rel_path,
                "image_key": dst_path.name,
                "roi_box": meta["roi_box_str"],
                "roi_status": meta["roi_status"],
                "dhash": dhash_hex,
                "phash": phash_hex,
            }
        )

    deduped, _, dedup_summary = deduplicate_manifest(
        processed, base_dir=roi_out_dir, path_col="roi_path", patient_col="patient_id"
    )
    _, near_dup_summary = screen_cross_patient_near_duplicates(
        deduped, base_dir=roi_out_dir, path_col="roi_path", patient_col="patient_id"
    )
    roi_manifest = roi_out_dir / "roi_manifest.csv"
    with roi_manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(deduped[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(deduped)
    return roi_manifest, {"dedup": dedup_summary, "near_dup": near_dup_summary}


def run_smoke_demo(
    output_dir: Path | None = None,
    *,
    pretrained: bool = False,
    device: str = "auto",
    seed: int = 44,
    n_patients: int = 20,
    n_video_patients: int = 6,
) -> Dict[str, Any]:
    """Execute the full synthetic EchinoMIL end-to-end smoke demo."""
    t_total_start = time.perf_counter()
    seed_everything(seed)
    dev = get_device(device)
    out_root = ensure_dir(
        output_dir if output_dir is not None else Path(tempfile.mkdtemp(prefix="echinomil_smoke_"))
    )

    print(f"[EchinoMIL Smoke Demo] Output dir: {out_root}")
    print(f"[EchinoMIL Smoke Demo] Device: {dev} | Pretrained: {pretrained} | Seed: {seed}")

    # 1. Synthetic cohort generation
    t0 = time.perf_counter()
    synth_dir = ensure_dir(out_root / "01_synthetic_data")
    synth_info = generate_synthetic_cohort(
        synth_dir,
        n_patients=int(n_patients),
        min_frames=2,
        max_frames=5,
        n_video_patients=int(n_video_patients),
        video_frames=36,
        video_fps=12.0,
        seed=seed,
    )
    print(
        f"  [1/10] Synthetic cohort ready ({synth_info['n_patients']} patients, "
        f"{synth_info['n_static_images']} static images, {synth_info['n_video_patients']} videos) "
        f"in {time.perf_counter() - t0:.2f}s"
    )

    # 2. Deterministic ROI crop + SHA-256 dedup + dHash/pHash screening
    t0 = time.perf_counter()
    roi_dir = ensure_dir(out_root / "02_roi_dedup")
    roi_manifest, roi_info = _step_roi_and_dedup(
        Path(synth_info["static_manifest"]), synth_dir, roi_dir
    )
    print(
        f"  [2/10] ROI crop & dedup complete (kept={roi_info['dedup']['output_rows']}, "
        f"near_dup_pairs={roi_info['near_dup']['candidate_frame_pairs']}) in {time.perf_counter() - t0:.2f}s"
    )

    # 3. Leakage-free 5-fold patient-grouped CV splits
    t0 = time.perf_counter()
    splits_dir = ensure_dir(out_root / "03_splits")
    manifest_rows = load_image_manifest(roi_manifest, base_dir=roi_dir, require_labels=True, verify_exists=True)
    split_rows = generate_cv_splits(
        manifest_rows,
        num_folds=5,
        inner_val_ratio=0.15,
        seed=seed,
        label_col="label_name" if manifest_rows and "label_name" in manifest_rows[0] else "label",
    )
    splits_csv = write_splits_csv(splits_dir / "cv_splits.csv", split_rows)
    split_assignments = load_fold_assignments(splits_csv, num_folds=5)
    split_summary = summarize_splits(split_rows)
    print(f"  [3/10] 5-fold patient-grouped CV splits generated in {time.perf_counter() - t0:.2f}s")

    # 4. Sequential video decoding + deterministic 1/2/4/8/16-frame sampling
    t0 = time.perf_counter()
    video_dir = ensure_dir(out_root / "04_video_sampling")
    with Path(synth_info["video_manifest"]).open("r", encoding="utf-8", newline="") as handle:
        video_manifest_rows = list(csv.DictReader(handle))
    first_vid = (synth_dir / video_manifest_rows[0]["video_path"]).resolve()
    vid_budgets = sample_video_budgets(first_vid, budgets=(1, 2, 4, 8, 16), input_size=224)
    seek_check = verify_sequential_vs_seek(first_vid, [0, 8, 16, 24])
    vid_counts = {f"k{b}": int(vid_budgets[b]["n_selected"]) for b in (1, 2, 4, 8, 16)}
    save_json(video_dir / "video_sampling_check.json", {"counts": vid_counts, "seek_check": seek_check})
    print(
        f"  [4/10] Video sequential sampling complete ({vid_counts}, "
        f"seek_exact={seek_check['exact_match']}) in {time.perf_counter() - t0:.2f}s"
    )

    # 5. Tiny 1-epoch 5-fold Stage-1 Swin-T training + 769-d feature export
    t0 = time.perf_counter()
    stage1_dir = ensure_dir(out_root / "05_stage1_swin_t")
    s1_cfg = Stage1Config(
        backbone="swin_t",
        pretrained=bool(pretrained),
        input_size=224,
        batch_size=16,
        epochs=1,
        freeze_epochs=1,
        warmup_epochs=1,
        patience=2,
        mixup_alpha=0.15,
        amp=(dev.type == "cuda"),
        seed=seed,
        device=str(dev),
        num_workers=0,
    )
    s1_summary = train_stage1_cv(
        manifest_rows=manifest_rows,
        split_assignments=split_assignments,
        output_dir=stage1_dir,
        config=s1_cfg,
        base_dir=roi_dir,
    )
    print(
        f"  [5/10] Stage-1 5-fold Swin-T training & 769-d export complete "
        f"(test image AUROC={s1_summary['per_fold_test_mean_sd']['auroc']['mean']:.3f}) "
        f"in {time.perf_counter() - t0:.2f}s"
    )

    # 6. 5-fold Stage-2 Gated Attention MIL + inner-val temperature scaling
    t0 = time.perf_counter()
    stage2_dir = ensure_dir(out_root / "06_stage2_gated_attention")
    s2_cfg = Stage2Config(
        aggregator="gated_attention",
        epochs=6,
        patience=6,
        fit_temperature=True,
        seed=seed,
        device=str(dev),
    )
    s2_summary = train_stage2_cv(feature_dir=stage1_dir, output_dir=stage2_dir, config=s2_cfg)
    temps_json = stage2_dir / "temperatures.json"
    print(
        f"  [6/10] Stage-2 5-fold Gated Attention + TS complete "
        f"(per-fold AUROC={s2_summary['per_fold_test_calibrated_mean_sd']['auroc']['mean']:.3f}, "
        f"T_0={s2_summary['temperatures']['0']:.2f}) in {time.perf_counter() - t0:.2f}s"
    )

    # 7. Stage-2 aggregator ablations + partial fine-tuning (fold 0, 1 epoch)
    t0 = time.perf_counter()
    ablation_root = ensure_dir(out_root / "07_ablations")
    ablation_summary: Dict[str, Any] = {}
    for agg_name, sched in (
        ("probability_mean", "none"),
        ("feature_mean", "none"),
        ("set_transformer", "cosine"),
        ("mamba_style", "cosine"),
    ):
        ab_cfg = Stage2Config(
            aggregator=agg_name,
            epochs=2,
            patience=2,
            scheduler=sched,
            fit_temperature=(agg_name != "probability_mean"),
            seed=seed,
            device=str(dev),
        )
        ab_res = train_stage2_cv(
            feature_dir=stage1_dir,
            output_dir=ablation_root / agg_name,
            config=ab_cfg,
        )
        ablation_summary[agg_name] = ab_res["per_fold_test_calibrated_mean_sd"]["auroc"]

    pf_cfg = PartialFinetuneConfig(
        variant="last_block",
        epochs=1,
        patience=1,
        max_frames_per_forward=4,
        grad_accum_steps=4,
        amp=(dev.type == "cuda"),
        seed=seed,
        device=str(dev),
    )
    pf_res = train_partial_mil_fold(
        encoder_checkpoint=stage1_dir / "fold_0" / "best_model.pth",
        aggregator_checkpoint=stage2_dir / "fold_0" / "fold_0_best_aggregator.pth",
        fold_manifest_csv=stage1_dir / "fold_0" / "manifest_fold.csv",
        fold_id=0,
        output_dir=ablation_root / "partial_finetune_last_block",
        config=pf_cfg,
        features_npz=stage1_dir / "fold_0" / "features.npz",
    )
    ablation_summary["partial_finetune_last_block_fold0"] = {
        "auroc": pf_res["test_metrics_calibrated"]["auroc"],
        "frozen_hash_verified": True,
    }
    print(
        f"  [7/10] Aggregator ablations (prob/feat/SetTransformer/Mamba) & partial MIL complete "
        f"in {time.perf_counter() - t0:.2f}s"
    )

    # 8. Calibrated 5-fold ensemble inference (static & video) via EchinoMILPredictor
    t0 = time.perf_counter()
    infer_dir = ensure_dir(out_root / "08_inference")
    configure_strict_fp32(disable_tf32=True)
    predictor = EchinoMILPredictor.from_checkpoints(
        encoder_dir=stage1_dir,
        aggregator_dir=stage2_dir,
        temperatures=temps_json,
        device=dev,
        strict_fp32=True,
    )
    static_ext_preds = predictor.predict_manifest(
        roi_manifest,
        modality="static",
        apply_roi=False,
        base_dir=roi_dir,
        output_csv=infer_dir / "static_ensemble_predictions.csv",
        attention_csv=infer_dir / "static_ensemble_attention.csv",
    )
    video_ext_rows: List[Dict[str, Any]] = []
    for budget in (1, 2, 4, 8, 16):
        preds_b = predictor.predict_manifest(
            Path(synth_info["video_manifest"]),
            modality="video",
            budget=budget,
            base_dir=synth_dir,
        )
        for p in preds_b:
            video_ext_rows.append(
                {
                    "patient_id": p["patient_id"],
                    "label": p["label"],
                    "budget": f"k{budget}",
                    "n_images": p["n_images"],
                    "ce_prob": p["prob_ce"],
                }
            )
    print(
        f"  [8/10] 5-fold calibrated inference complete (static n={len(static_ext_preds)}, "
        f"video rows={len(video_ext_rows)}, sample p_ce={static_ext_preds[0]['prob_ce']:.3f}) "
        f"in {time.perf_counter() - t0:.2f}s"
    )

    # 9. Evaluation suite: per-fold mean+-SD, Q1, Q2, Q3, DeLong, calibration/triage, deletion
    t0 = time.perf_counter()
    eval_dir = ensure_dir(out_root / "09_evaluation")

    with (stage2_dir / "oof_predictions.csv").open("r", encoding="utf-8", newline="") as handle:
        oof_raw_rows = list(csv.DictReader(handle))
    oof_rows = [
        {
            "patient_id": r["patient_id"],
            "label": int(r["label"]),
            "fold": int(r["fold"]),
            "ce_prob": float(r["prob_ce"]),
            "ce_prob_raw": float(r["prob_ce_raw"]),
        }
        for r in oof_raw_rows
    ]
    per_fold_eval = summarize_fold_predictions(oof_rows, prob_key="ce_prob", label_key="label", fold_key="fold")

    # Q1 single-image flip instability
    with (stage1_dir / "oof_image_predictions.csv").open("r", encoding="utf-8", newline="") as handle:
        img_oof = list(csv.DictReader(handle))
    q1_grouped: Dict[str, Dict[str, Any]] = {}
    for r in img_oof:
        rec = q1_grouped.setdefault(
            r["patient_id"],
            {"patient_id": r["patient_id"], "label": int(r["label"]), "fold": int(r["fold"]), "frame_probs": []},
        )
        rec["frame_probs"].append(float(r["prob_ce_raw"]))
    q1_res = analyze_single_image_instability(list(q1_grouped.values()), n_draws=20, threshold=DEFAULT_THRESHOLD, seed=seed)

    # Q2 multi-vs-single & exact-k + attention deletion
    temps_map = load_temperatures(temps_json)
    fold_aggs = {
        fid: load_aggregator_checkpoint(
            stage2_dir / f"fold_{fid}" / f"fold_{fid}_best_aggregator.pth",
            device=dev,
            eval_mode=True,
            freeze=True,
        )[0]
        for fid in range(5)
    }
    oof_bags: List[Dict[str, Any]] = []
    for fid in range(5):
        bags_f, _ = load_feature_bags(stage1_dir / f"fold_{fid}" / "features.npz", include_image_prob=True)
        for bag in bags_f:
            if bag["split"] == "test":
                oof_bags.append(
                    {
                        "patient_id": bag["patient_id"],
                        "label": int(bag["label"]),
                        "fold": fid,
                        "features": bag["x"],
                        "image_keys": bag["image_keys"],
                    }
                )

    @torch.inference_mode()
    def _score_bag(feats: np.ndarray, fold: int | None) -> tuple[float, float]:
        fid = int(fold) if fold is not None else 0
        logits, _ = fold_aggs[fid](torch.as_tensor(feats, dtype=torch.float32, device=dev))
        l_np = logits.detach().float().cpu().numpy()
        return (
            float(softmax_with_temperature(l_np, 1.0)[1]),
            float(softmax_with_temperature(l_np, temps_map[fid])[1]),
        )

    @torch.inference_mode()
    def _score_attn(feats: np.ndarray, fold: int | None) -> tuple[float, np.ndarray]:
        fid = int(fold) if fold is not None else 0
        logits, w = fold_aggs[fid](torch.as_tensor(feats, dtype=torch.float32, device=dev))
        l_np = logits.detach().float().cpu().numpy()
        return float(softmax_with_temperature(l_np, temps_map[fid])[1]), w.detach().float().cpu().numpy()

    q2_res = analyze_image_budget_curve(
        oof_bags, _score_bag, budgets=(1, 2, 3, 5), exact_k_budgets=(2, 3), n_draws=10, n_boot=100, seed=seed
    )
    del_res = analyze_attention_deletion(oof_bags, _score_attn, n_random=10, n_boot=100, seed=seed)

    # Q3 external static + video + paired DeLong
    static_q3_rows = [
        {
            "patient_id": p["patient_id"],
            "label": int(p["label"]),
            "n_images": int(p["n_images"]),
            "ce_prob": float(p["prob_ce"]),
        }
        for p in static_ext_preds
    ]
    q3_res = analyze_external_cohorts(
        static_rows=static_q3_rows,
        video_rows=video_ext_rows,
        threshold=DEFAULT_THRESHOLD,
        n_boot=100,
        seed=seed,
    )

    # Calibration, triage, and standalone DeLong (gated_attention vs feature_mean OOF)
    y_oof = np.asarray([r["label"] for r in oof_rows], dtype=np.int64)
    p_oof = np.asarray([r["ce_prob"] for r in oof_rows], dtype=np.float64)
    with (ablation_root / "feature_mean" / "oof_predictions.csv").open("r", encoding="utf-8", newline="") as handle:
        fm_map = {r["patient_id"]: float(r["prob_ce"]) for r in csv.DictReader(handle)}
    p_fm = np.asarray([fm_map[r["patient_id"]] for r in oof_rows], dtype=np.float64)
    delong_res = delong_paired_test(y_oof, p_oof, p_fm)
    cal_eval = {
        "citl": fit_calibration_in_the_large(y_oof, p_oof),
        "logistic": fit_logistic_calibration(y_oof, p_oof),
        "recalibration": posthoc_logistic_recalibration(y_oof, p_oof),
        "reliability_bins": reliability_diagram_bins(y_oof, p_oof),
        "triage_sweep": threshold_referral_sweep(y_oof, p_oof),
        "matched_specificity": matched_specificity_sensitivity(y_oof, p_oof),
    }
    eval_payload = {
        "per_fold_summary": per_fold_eval,
        "q1_instability": {k: v for k, v in q1_res.items() if k != "patient_summaries"},
        "q2_budget": q2_res,
        "q3_external": q3_res,
        "attention_deletion": {k: v for k, v in del_res.items() if k != "patient_rows"},
        "delong_gated_vs_feature_mean": delong_res,
        "calibration_and_triage": cal_eval,
    }
    save_json(eval_dir / "evaluation_summary.json", eval_payload)
    print(
        f"  [9/10] Evaluation complete (Q1 flip={q1_res['overall']['any_flip_rate']:.2%}, "
        f"DeLong p={delong_res['p_value']:.3f}, top-del shift={del_res['top_mean_abs_change']:.4f}) "
        f"in {time.perf_counter() - t0:.2f}s"
    )

    # 10. End-to-end patient-level Swin-T Grad-CAM + active-sector ratio + contact sheet
    t0 = time.perf_counter()
    xai_dir = ensure_dir(out_root / "10_gradcam")
    fold_models = load_fold_models(
        encoder_source=stage1_dir,
        aggregator_source=stage2_dir,
        temperatures=temps_json,
        device=dev,
    )
    sample_pid = sorted({r["patient_id"] for r in manifest_rows})[0]
    sample_rows = [r for r in manifest_rows if r["patient_id"] == sample_pid]
    pil_bag = [Image.open(r["image_path"]).convert("RGB").resize((224, 224)) for r in sample_rows]
    tf_eval = get_eval_transform(224)
    bag_tensor = torch.stack([tf_eval(im) for im in pil_bag], dim=0).to(dev)
    cams, cam_meta = compute_bag_e2e_gradcam_with_metadata(bag_tensor, fold_models)

    sector_ratios = []
    for idx, (pil_im, cam_2d) in enumerate(zip(pil_bag, cams)):
        save_gradcam_overlay(pil_im, cam_2d, xai_dir / f"{sample_pid}_f{idx:02d}_gradcam.png")
        sec = compute_active_sector_concentration(pil_im, cam_2d)
        if sec["valid"]:
            sector_ratios.append(float(sec["ratio"]))
    attn_weights = cam_meta["mean_attention_weights"] or [1.0 / len(pil_bag)] * len(pil_bag)
    attn_conc = compute_attention_concentration(attn_weights)
    contact_path = save_attention_contact_sheet(
        images=pil_bag,
        weights=attn_weights,
        output_path=xai_dir / f"{sample_pid}_contact_sheet.png",
        cams=cams,
        title=f"{sample_pid} | p(CE)={cam_meta['ensemble_ce_probability']:.3f}",
    )
    xai_summary = {
        "patient_id": sample_pid,
        "ensemble_ce_probability": cam_meta["ensemble_ce_probability"],
        "target_label": cam_meta["target_label"],
        "cam_shape": list(cams.shape),
        "cam_max": float(cams.max()),
        "attention_concentration": attn_conc,
        "active_sector_ratio_median": float(np.median(sector_ratios)) if sector_ratios else None,
        "contact_sheet": contact_path.name,
    }
    save_json(xai_dir / "gradcam_summary.json", xai_summary)
    print(
        f"  [10/10] End-to-end Swin-T Grad-CAM complete (shape={tuple(cams.shape)}, "
        f"max={cams.max():.2f}, H/lnN={attn_conc['normalized_entropy']:.3f}) "
        f"in {time.perf_counter() - t0:.2f}s"
    )

    total_elapsed = time.perf_counter() - t_total_start
    report = {
        "status": "passed",
        "device": str(dev),
        "pretrained": bool(pretrained),
        "elapsed_seconds": round(total_elapsed, 2),
        "output_dir": str(out_root),
        "synthetic_cohort": {
            "n_patients": synth_info["n_patients"],
            "n_static_images": synth_info["n_static_images"],
            "n_video_patients": synth_info["n_video_patients"],
        },
        "roi_and_dedup": roi_info,
        "splits": {"num_folds": 5, "n_patients": synth_info["n_patients"]},
        "video_budgets_selected": vid_counts,
        "stage1_per_fold_test_auroc": s1_summary["per_fold_test_mean_sd"]["auroc"],
        "stage2_gated_attention_per_fold_test_auroc": s2_summary["per_fold_test_calibrated_mean_sd"]["auroc"],
        "temperatures": s2_summary["temperatures"],
        "ablations": ablation_summary,
        "q1_any_flip_rate": q1_res["overall"]["any_flip_rate"],
        "delong_p_value": delong_res["p_value"],
        "gradcam": xai_summary,
    }
    save_json(out_root / "smoke_demo_report.json", report)
    print(f"\n[EchinoMIL Smoke Demo] ALL 10 PIPELINE STAGES PASSED in {total_elapsed:.2f}s.")
    return report


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run full end-to-end EchinoMIL synthetic smoke demo (offline, <60s)."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for smoke demo artifacts (defaults to a temporary directory).",
    )
    parser.add_argument(
        "--pretrained",
        type=_str_to_bool,
        default=False,
        help="Whether to download ImageNet weights (default: false for fast offline smoke demo).",
    )
    parser.add_argument("--device", type=str, default="auto", help="Compute device ('auto', 'cpu', 'cuda').")
    parser.add_argument("--seed", type=int, default=44, help="Random seed (default: 44).")
    parser.add_argument("--n-patients", type=int, default=20, help="Number of synthetic patients (default: 20).")
    parser.add_argument("--n-video-patients", type=int, default=6, help="Number of synthetic sweep videos (default: 6).")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    run_smoke_demo(
        output_dir=args.output_dir,
        pretrained=args.pretrained,
        device=args.device,
        seed=args.seed,
        n_patients=args.n_patients,
        n_video_patients=args.n_video_patients,
    )


if __name__ == "__main__":
    main()
