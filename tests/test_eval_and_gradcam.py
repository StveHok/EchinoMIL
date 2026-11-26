"""Unit tests for evaluation metrics, statistical tests, calibration, Q1/Q2/Q3 analyses, and Grad-CAM."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy import stats
from scipy.special import expit, logit

from echinomil.evaluation.analyses import (
    analyze_attention_deletion,
    analyze_external_cohorts,
    analyze_image_budget_curve,
    analyze_single_image_instability,
    select_deterministic_single_image_index,
)
from echinomil.evaluation.calibration_analysis import (
    fit_calibration_in_the_large,
    fit_logistic_calibration,
    matched_specificity_sensitivity,
    posthoc_logistic_recalibration,
    reliability_diagram_bins,
    threshold_referral_sweep,
)
from echinomil.evaluation.metrics import (
    brier_score,
    compute_auprc,
    compute_auroc,
    compute_binary_metrics,
    expected_calibration_error,
    negative_log_likelihood,
    per_fold_summary,
    summarize_fold_predictions,
    wilson_ci,
)
from echinomil.evaluation.statistics import (
    delong_auroc_ci,
    delong_paired_test,
    paired_permutation_test,
    paired_stratified_bootstrap,
    stratified_bootstrap_ci,
)
from echinomil.interpretability.attention import (
    compute_attention_concentration,
    save_attention_contact_sheet,
)
from echinomil.interpretability.gradcam import (
    compute_active_sector_concentration,
    compute_bag_e2e_gradcam,
    compute_bag_e2e_gradcam_with_metadata,
    overlay_gradcam_heatmap,
    save_gradcam_overlay,
)
from echinomil.models.aggregators import GatedAttentionMIL
from echinomil.models.checkpoint import FoldModel
from echinomil.models.encoders import SwinTEncoder


def _reference_delong_slow(y_true: np.ndarray, scores_a: np.ndarray, scores_b: np.ndarray) -> tuple[float, float, float, float]:
    """Direct O(m * n) DeLong structural-components reference for exactness verification."""
    pos = y_true == 1
    neg = y_true == 0

    def _components(scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = scores[pos]
        y = scores[neg]
        psi = (x[:, None] > y[None, :]).astype(np.float64) + 0.5 * (x[:, None] == y[None, :]).astype(np.float64)
        return psi.mean(axis=1), psi.mean(axis=0)

    v10_a, v01_a = _components(scores_a)
    v10_b, v01_b = _components(scores_b)
    m, n = len(v10_a), len(v01_a)
    auc_a = float(v10_a.mean())
    auc_b = float(v10_b.mean())
    s10 = np.cov(np.vstack([v10_a, v10_b]), ddof=1)
    s01 = np.cov(np.vstack([v01_a, v01_b]), ddof=1)
    cov = s10 / m + s01 / n
    var_diff = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    se_diff = math.sqrt(max(var_diff, 0.0))
    z_stat = (auc_a - auc_b) / se_diff if se_diff > 0 else 0.0
    p_val = float(2.0 * stats.norm.sf(abs(z_stat)))
    return auc_a, auc_b, se_diff, p_val


class TestCoreMetrics:
    def test_auroc_auprc_brier_nll_ece_and_wilson(self) -> None:
        y = np.array([0, 0, 0, 1, 1, 1])
        p_perfect = np.array([0.05, 0.1, 0.2, 0.8, 0.9, 0.95])
        p_reversed = 1.0 - p_perfect
        p_tied = np.full(6, 0.5)

        assert compute_auroc(y, p_perfect) == pytest.approx(1.0)
        assert compute_auroc(y, p_reversed) == pytest.approx(0.0)
        assert compute_auroc(y, p_tied) == pytest.approx(0.5)
        assert math.isnan(compute_auroc(np.zeros(4, dtype=int), np.linspace(0.1, 0.9, 4)))

        assert compute_auprc(y, p_perfect) == pytest.approx(1.0)
        assert math.isnan(compute_auprc(np.zeros(4, dtype=int), np.linspace(0.1, 0.9, 4)))

        # Brier, NLL (safe on exact 0/1 via clipping), ECE
        assert brier_score([0, 1], [0.2, 0.8]) == pytest.approx(0.04)
        nll_extreme = negative_log_likelihood([0, 1], [1.0, 0.0], eps=1e-7)
        assert math.isfinite(nll_extreme)
        assert nll_extreme == pytest.approx(-math.log(1e-7), rel=1e-6)
        assert expected_calibration_error([0, 0, 1, 1], [0.05, 0.05, 0.95, 0.95], n_bins=10) == pytest.approx(0.05)

        # Wilson CI matches manuscript 400/540 = 74.1% (70.2%-77.6%)
        lo, hi = wilson_ci(400, 540, confidence=0.95)
        assert lo == pytest.approx(0.702, abs=0.002)
        assert hi == pytest.approx(0.776, abs=0.002)
        assert wilson_ci(0, 10)[0] == pytest.approx(0.0, abs=1e-12)
        assert wilson_ci(10, 10)[1] == pytest.approx(1.0, abs=1e-12)

    def test_binary_metrics_and_per_fold_summary(self) -> None:
        y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        p = np.array([0.1, 0.2, 0.49, 0.6, 0.4, 0.5, 0.8, 0.9])
        m = compute_binary_metrics(y, p, threshold=0.5)
        # AE: 3 TN (0.1, 0.2, 0.49), 1 FP (0.6); CE: 1 FN (0.4), 3 TP (0.5, 0.8, 0.9)
        assert (m["tp"], m["tn"], m["fp"], m["fn"]) == (3, 3, 1, 1)
        assert m["sensitivity"] == pytest.approx(0.75)
        assert m["specificity"] == pytest.approx(0.75)
        assert m["accuracy"] == pytest.approx(0.75)
        assert m["ppv"] == pytest.approx(0.75)
        assert m["npv"] == pytest.approx(0.75)
        assert m["f1"] == pytest.approx(0.75)

        # Per-fold mean +/- SD must weight each fold equally (NOT pooled OOF)
        rows = []
        # Fold 0: 4 patients, accuracy = 1.0
        for y_i, p_i in ((0, 0.1), (0, 0.2), (1, 0.8), (1, 0.9)):
            rows.append({"fold": 0, "label": y_i, "ce_prob": p_i})
        # Fold 1: 12 patients, accuracy = 0.5
        for _ in range(3):
            rows.extend([
                {"fold": 1, "label": 0, "ce_prob": 0.1},
                {"fold": 1, "label": 0, "ce_prob": 0.9},
                {"fold": 1, "label": 1, "ce_prob": 0.1},
                {"fold": 1, "label": 1, "ce_prob": 0.9},
            ])
        folded = summarize_fold_predictions(rows)
        assert folded["summary_method"] == "per_fold_mean_sd"
        # Equal-weight fold mean of (1.0, 0.5) is 0.75, whereas pooled accuracy is 10/16 = 0.625
        assert folded["summary"]["accuracy"]["mean"] == pytest.approx(0.75)
        assert folded["summary"]["accuracy"]["sd"] == pytest.approx(np.std([1.0, 0.5], ddof=1))

        pf = per_fold_summary([{"auroc": 0.80}, {"auroc": 0.85}, {"auroc": 0.90}])
        assert pf["auroc"]["mean"] == pytest.approx(0.85)
        assert pf["auroc"]["t_ci_low"] < 0.85 < pf["auroc"]["t_ci_high"]


class TestStatisticsAndDeLong:
    def test_stratified_bootstrap_and_paired_permutation(self) -> None:
        rng = np.random.default_rng(44)
        y = np.array([0] * 30 + [1] * 30)
        folds = np.tile(np.arange(5), 12)
        probs_a = np.clip(np.where(y == 1, rng.normal(0.78, 0.15, 60), rng.normal(0.25, 0.15, 60)), 0.01, 0.99)
        probs_b = np.clip(np.where(y == 1, rng.normal(0.55, 0.20, 60), rng.normal(0.45, 0.20, 60)), 0.01, 0.99)

        ci = stratified_bootstrap_ci(y, probs_a, metric="auroc", n_boot=200, seed=44)
        assert ci["ci_low"] <= ci["point"] <= ci["ci_high"]
        assert ci["stratification"] == "class"

        ci_fold = stratified_bootstrap_ci(y, probs_a, metric="auroc", n_boot=100, seed=44, folds=folds)
        assert ci_fold["stratification"] == "fold_and_class"

        paired = paired_stratified_bootstrap(y, probs_a, probs_b, metric="auroc", n_boot=200, seed=44)
        assert paired["delta_a_minus_b"] > 0.0
        assert paired["ci_low"] > 0.0

        # Permutation exact formula P = (k + 1) / (n_perm + 1)
        perm_same = paired_permutation_test(y, probs_a, probs_a, metric="auroc", n_perm=100, seed=42)
        assert perm_same["observed_delta_a_minus_b"] == pytest.approx(0.0)
        assert perm_same["n_exceed"] == 100
        assert perm_same["p_value"] == pytest.approx(1.0)

        perm_diff = paired_permutation_test(y, probs_a, probs_b, metric="auroc", n_perm=200, seed=42, folds=folds)
        expected_p = (perm_diff["n_exceed"] + 1) / 201.0
        assert perm_diff["p_value"] == pytest.approx(expected_p)
        assert perm_diff["p_value"] < 0.05

    def test_fast_delong_exactness_scale_invariance_and_edge_cases(self) -> None:
        rng = np.random.default_rng(2026)
        y = np.array([0] * 35 + [1] * 25)
        pa = np.clip(np.where(y == 1, rng.normal(0.75, 0.18, 60), rng.normal(0.32, 0.18, 60)), 0.01, 0.99)
        pb = np.clip(np.where(y == 1, rng.normal(0.60, 0.22, 60), rng.normal(0.42, 0.22, 60)), 0.01, 0.99)
        # Inject exact ties to verify midrank handling
        pa[[0, 1, 35, 36]] = 0.50
        pb[[2, 3, 37]] = 0.55

        res = delong_paired_test(y, pa, pb)
        ref_a, ref_b, ref_se, ref_p = _reference_delong_slow(y, pa, pb)
        assert res["auroc_a"] == pytest.approx(ref_a, abs=1e-12)
        assert res["auroc_b"] == pytest.approx(ref_b, abs=1e-12)
        assert res["se_diff"] == pytest.approx(ref_se, abs=1e-12)
        assert res["p_value"] == pytest.approx(ref_p, abs=1e-12)

        # Single-model DeLong CI consistency
        single_ci = delong_auroc_ci(y, pa)
        assert single_ci["auroc"] == pytest.approx(res["auroc_a"], abs=1e-12)
        assert single_ci["se"] == pytest.approx(res["se_a"], abs=1e-12)

        # Strictly monotonic rescaling leaves DeLong test invariant
        pa_shifted = expit(2.5 * logit(pa) - 1.2)
        res_shifted = delong_paired_test(y, pa_shifted, pb)
        assert res_shifted["auroc_a"] == pytest.approx(res["auroc_a"], abs=1e-12)
        assert res_shifted["z_stat"] == pytest.approx(res["z_stat"], abs=1e-12)
        assert res_shifted["p_value"] == pytest.approx(res["p_value"], abs=1e-12)

        # Identical predictions -> delta = 0, p_value = 1.0
        res_same = delong_paired_test(y, pa, pa)
        assert res_same["delta_a_minus_b"] == pytest.approx(0.0)
        assert res_same["z_stat"] == pytest.approx(0.0)
        assert res_same["p_value"] == pytest.approx(1.0)

        # Reversed predictions -> large significant delta and antisymmetric z_stat
        pa_rev = 1.0 - pa
        res_rev = delong_paired_test(y, pa, pa_rev)
        res_rev_swap = delong_paired_test(y, pa_rev, pa)
        assert res_rev["delta_a_minus_b"] > 0.3
        assert res_rev["p_value"] < 0.001
        assert res_rev["z_stat"] == pytest.approx(-res_rev_swap["z_stat"], abs=1e-12)


class TestCalibrationAndTriage:
    def test_citl_joint_logistic_recalibration_and_triage(self) -> None:
        rng = np.random.default_rng(101)
        n = 600
        raw_lp = rng.normal(0.0, 1.0, size=n)
        true_alpha = -1.1
        true_beta = 1.7
        true_probs = expit(true_alpha + true_beta * raw_lp)
        y = (rng.random(n) < true_probs).astype(np.int64)
        pred_probs = np.clip(expit(raw_lp), 1e-5, 1.0 - 1e-5)

        citl = fit_calibration_in_the_large(y, pred_probs)
        assert citl["converged"] is True
        assert citl["citl"] < -0.5
        assert citl["nll_after"] < citl["nll_before"]

        cal = fit_logistic_calibration(y, pred_probs)
        assert cal["converged"] is True
        assert cal["intercept"] == pytest.approx(true_alpha, abs=0.35)
        assert cal["slope"] == pytest.approx(true_beta, abs=0.35)

        recal = posthoc_logistic_recalibration(y, pred_probs)
        assert recal["metrics_after"]["nll"] <= recal["metrics_before"]["nll"] + 1e-6
        assert recal["metrics_after"]["brier"] <= recal["metrics_before"]["brier"] + 1e-6
        assert recal["metrics_after"]["auroc"] == pytest.approx(recal["metrics_before"]["auroc"], abs=1e-9)

        bins = reliability_diagram_bins(y, pred_probs, n_bins=10)
        assert sum(b["n"] for b in bins) == n
        for b in bins:
            assert b["wilson_low"] <= b["observed_freq"] + 1e-12
            assert b["observed_freq"] <= b["wilson_high"] + 1e-12

        sweep = threshold_referral_sweep(y, pred_probs, target_ae_specificity=0.90)
        assert sweep["at_target_specificity"]["ae_specificity"] >= 0.90 - 1e-12
        assert sweep["ae_specificity"][0] <= sweep["ae_specificity"][-1]
        assert sweep["predicted_ae_referral_rate"][0] <= sweep["predicted_ae_referral_rate"][-1]

        matched = matched_specificity_sensitivity(y, pred_probs, target_specificities=(0.80, 0.90))
        assert matched["spec_80"]["ae_specificity"] >= 0.80 - 1e-12
        assert matched["spec_90"]["ae_specificity"] >= 0.90 - 1e-12
        assert matched["spec_80"]["ce_sensitivity"] >= matched["spec_90"]["ce_sensitivity"]


class TestPaperAnalyses:
    def test_q1_instability_and_exact_pairwise_disagreement(self) -> None:
        # Patient 1: 4 images, 2 predicted CE (>=0.5), 2 AE (<0.5)
        # Exact pairwise disagreement = 2 * 2 * 2 / (4 * 3) = 8 / 12 = 2/3
        # Patient 2: 5 images, all CE -> disagreement = 0, always_correct = True
        # Patient 3: 3 images, all CE but label AE -> disagreement = 0, always_incorrect = True
        records = [
            {"patient_id": "P1", "label": 1, "fold": 0, "frame_probs": [0.2, 0.3, 0.8, 0.9]},
            {"patient_id": "P2", "label": 1, "fold": 0, "frame_probs": [0.7, 0.8, 0.85, 0.9, 0.95]},
            {"patient_id": "P3", "label": 0, "fold": 1, "frame_probs": [0.6, 0.7, 0.8]},
        ]
        res = analyze_single_image_instability(records, n_draws=100, threshold=0.5, seed=44)
        by_pid = {r["patient_id"]: r for r in res["patient_summaries"]}

        assert by_pid["P1"]["exact_pairwise_disagreement"] == pytest.approx(2.0 / 3.0)
        assert by_pid["P1"]["exhaustive_any_flip"] is True
        assert by_pid["P1"]["prob_range"] == pytest.approx(0.7)
        assert by_pid["P1"]["prob_range_ge_0_5"] is True
        assert by_pid["P1"]["stratum"] == "2-4"

        assert by_pid["P2"]["exact_pairwise_disagreement"] == pytest.approx(0.0)
        assert by_pid["P2"]["stability_state"] == "always_correct"
        assert by_pid["P2"]["stratum"] == "5-8"

        assert by_pid["P3"]["exact_pairwise_disagreement"] == pytest.approx(0.0)
        assert by_pid["P3"]["stability_state"] == "always_incorrect"

        assert res["overall"]["exact_pairwise_disagreement_mean"] == pytest.approx((2.0 / 3.0) / 3.0)

    def test_q2_budget_curve_exact_k_and_deterministic_selector(self) -> None:
        # Lexicographical keys ["a", "b", "c", "d"] -> (4 - 1) // 2 = 1 -> "b" (original index 2)
        assert select_deterministic_single_image_index(["d", "a", "b", "c"]) == 2
        assert select_deterministic_single_image_index(["z", "a", "m"]) == 2

        rng = np.random.default_rng(55)
        bags = []
        for i in range(20):
            label = i % 2
            n_img = 6 if i < 10 else 2
            # Noisy single-frame scores whose mean cleanly separates CE (1) from AE (0)
            base = 0.75 if label == 1 else 0.25
            feats = np.clip(base + rng.normal(0.0, 0.28, size=(n_img, 1)), 0.02, 0.98)
            bags.append({
                "patient_id": f"P{i:02d}",
                "label": label,
                "fold": (i // 2) % 2,
                "features": feats,
                "image_keys": [f"img_{j:02d}" for j in range(n_img)],
            })

        def _score_bag(subset: np.ndarray, _fold: int | None) -> float:
            return float(np.mean(subset))

        q2 = analyze_image_budget_curve(
            bags,
            _score_bag,
            budgets=(1, 2, 5),
            exact_k_budgets=(2, 5),
            n_draws=20,
            n_boot=100,
            seed=44,
        )
        assert q2["exact_k"]["2"]["n_eligible_patients"] == 20
        assert q2["exact_k"]["5"]["n_eligible_patients"] == 10
        assert q2["all_images"]["auroc"]["mean"] >= q2["max_k"]["1"]["auroc_mean"] - 0.05

    def test_q3_external_and_attention_deletion(self) -> None:
        static_rows = []
        video_rows = []
        rng = np.random.default_rng(77)
        for i in range(24):
            label = i % 2
            p_static = float(np.clip((0.78 if label else 0.26) + rng.normal(0.0, 0.12), 0.02, 0.98))
            static_rows.append({
                "patient_id": f"EXT_{i:02d}",
                "label": label,
                "ce_prob": p_static,
                "n_images": 1 if i < 12 else 3,
                "county": "A" if i % 3 == 0 else "B",
            })
            for bud, noise in (("k1", 0.22), ("k8", 0.10)):
                p_vid = float(np.clip((0.80 if label else 0.25) + rng.normal(0.0, noise), 0.02, 0.98))
                video_rows.append({
                    "patient_id": f"EXT_{i:02d}",
                    "label": label,
                    "budget": bud,
                    "ce_prob": p_vid,
                })

        q3 = analyze_external_cohorts(
            static_rows,
            video_rows,
            video_budgets=("k1", "k8"),
            primary_video_budget="k8",
            subgroup_col="county",
            n_boot=100,
            seed=44,
        )
        assert q3["static_single_image"]["point"]["n"] == 12
        assert q3["static_multi_image"]["point"]["n"] == 12
        assert set(q3["static_subgroups"].keys()) == {"A", "B"}
        assert q3["paired_video_primary_vs_k1"]["n_paired"] == 24
        assert q3["paired_video_vs_static"]["delong_video_minus_static"] is not None

        # Attention deletion: one informative frame with high attention dominates prediction
        del_bags = [
            {
                "patient_id": f"D{i:02d}",
                "label": i % 2,
                "features": np.array([[0.95, 0.90], [0.50, 0.05], [0.50, 0.05]], dtype=np.float64),
            }
            for i in range(6)
        ]

        def _score_with_attn(feats: np.ndarray, _fold: int | None) -> tuple[float, np.ndarray]:
            w = feats[:, 1] / np.sum(feats[:, 1])
            prob = float(np.sum(w * feats[:, 0]))
            return prob, w

        del_res = analyze_attention_deletion(del_bags, _score_with_attn, n_random=20, n_boot=100, seed=44)
        assert del_res["top_mean_abs_change"] > del_res["random_mean_abs_change"]
        assert del_res["mean_excess_abs_change"] > 0.0


class TestAttentionAndGradCAM:
    def test_attention_concentration_and_contact_sheet(
        self,
        synthetic_rgb_frame: np.ndarray,
        tmp_path: Path,
    ) -> None:
        uni = compute_attention_concentration([0.25, 0.25, 0.25, 0.25])
        assert uni["normalized_entropy"] == pytest.approx(1.0, abs=1e-9)
        assert uni["max_over_uniform"] == pytest.approx(1.0, abs=1e-9)
        assert uni["max_over_min"] == pytest.approx(1.0, abs=1e-9)

        peaked = compute_attention_concentration([0.8, 0.2])
        expected_h = -(0.8 * math.log(0.8) + 0.2 * math.log(0.2)) / math.log(2.0)
        assert peaked["normalized_entropy"] == pytest.approx(expected_h, abs=1e-9)
        assert peaked["max_over_min"] == pytest.approx(4.0, abs=1e-9)

        single = compute_attention_concentration([1.0])
        assert math.isnan(single["normalized_entropy"])

        out_png = tmp_path / "contact_sheet.png"
        cams = np.full((3, 224, 224), 0.5, dtype=np.float32)
        saved = save_attention_contact_sheet(
            [synthetic_rgb_frame, synthetic_rgb_frame, synthetic_rgb_frame],
            [0.6, 0.3, 0.1],
            out_png,
            frame_probs=[0.8, 0.5, 0.2],
            title="Synthetic Patient Contact Sheet",
            cams=cams,
        )
        assert saved.is_file()

    def test_swin_t_e2e_gradcam_dual_pathway_gradients(self, swin_fold_models: list[FoldModel]) -> None:
        torch.manual_seed(44)
        bag_images = torch.randn(3, 3, 224, 224)

        cam_bag, meta = compute_bag_e2e_gradcam_with_metadata(bag_images, swin_fold_models)
        assert cam_bag.shape == (3, 224, 224)
        assert cam_bag.dtype == np.float32
        assert np.isfinite(cam_bag).all()
        assert float(cam_bag.min()) >= 0.0
        assert float(cam_bag.max()) == pytest.approx(1.0, abs=1e-5)
        assert meta["n_folds"] == 2
        assert meta["n_frames"] == 3
        assert len(meta["mean_attention_weights"]) == 3
        assert sum(meta["mean_attention_weights"]) == pytest.approx(1.0, abs=1e-5)

        # Verify gradients flow independently through BOTH:
        # (1) the 768-d pooled embedding pathway and (2) the 1-d uncalibrated frame CE probability pathway
        base_encoder = swin_fold_models[0].encoder

        # Pathway 1: 768-d embedding only (zero out column 768 in instance projection)
        agg_embed_only = GatedAttentionMIL(input_dim=769, hidden_dim=64, attn_dim=32, dropout=0.0).eval()
        with torch.no_grad():
            agg_embed_only.instance[0].weight[:, 768].zero_()
        cam_embed = compute_bag_e2e_gradcam(bag_images, [(base_encoder, agg_embed_only, 1.0)], target_class=1)
        assert cam_embed.shape == (3, 224, 224)
        assert float(cam_embed.max()) == pytest.approx(1.0, abs=1e-5)

        # Pathway 2: 1-d frame CE probability only (zero out columns 0..767 in instance projection)
        agg_prob_only = GatedAttentionMIL(input_dim=769, hidden_dim=64, attn_dim=32, dropout=0.0).eval()
        with torch.no_grad():
            agg_prob_only.instance[0].weight[:, :768].zero_()
            agg_prob_only.instance[0].weight[:, 768].fill_(2.0)
            agg_prob_only.instance[0].bias.fill_(1.0)
            agg_prob_only.classifier[1].weight[1].fill_(1.0)
            agg_prob_only.classifier[1].weight[0].fill_(-1.0)
        cam_prob = compute_bag_e2e_gradcam(bag_images, [(base_encoder, agg_prob_only, 1.0)], target_class=1)
        assert cam_prob.shape == (3, 224, 224)
        assert float(cam_prob.max()) == pytest.approx(1.0, abs=1e-5)
        assert not np.allclose(cam_embed, cam_prob)

    def test_active_sector_concentration_and_overlay(self, tmp_path: Path) -> None:
        gray = np.full((224, 224), 100, dtype=np.uint8)

        # Central saliency concentrated inside [34:190, 34:190]
        cam_center = np.full((224, 224), 0.1, dtype=np.float32)
        cam_center[34:190, 34:190] = 0.9
        res_center = compute_active_sector_concentration(gray, cam_center)
        assert res_center["valid"] is True
        assert res_center["ratio"] == pytest.approx(9.0, rel=1e-4)

        # Uniform saliency -> ratio == 1.0
        cam_uniform = np.full((224, 224), 0.5, dtype=np.float32)
        res_uni = compute_active_sector_concentration(gray, cam_uniform)
        assert res_uni["valid"] is True
        assert res_uni["ratio"] == pytest.approx(1.0, rel=1e-4)

        # Dark frame below active_threshold=18 -> invalid / NaN ratio
        dark = np.full((224, 224), 10, dtype=np.uint8)
        res_dark = compute_active_sector_concentration(dark, cam_center)
        assert res_dark["valid"] is False
        assert math.isnan(res_dark["ratio"])

        # Overlay generation & saving
        rgb = np.stack([gray, gray, gray], axis=-1)
        overlay = overlay_gradcam_heatmap(rgb, cam_center, alpha=0.45)
        assert overlay.shape == (224, 224, 3)
        assert overlay.dtype == np.uint8
        saved = save_gradcam_overlay(rgb, cam_center, tmp_path / "overlay.png")
        assert saved.is_file()
