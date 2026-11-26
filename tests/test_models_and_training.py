"""Unit tests for encoders, MIL aggregators, partial fine-tuning, checkpoints, temperature scaling, and inference."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from echinomil.calibration.temperature import (
    apply_temperature,
    calibrate_fold_logits,
    ensemble_calibrated_probabilities,
    fit_temperature,
    load_temperatures as load_cal_temperatures,
    preserve_raw_probability_order,
    save_temperatures,
    softmax_with_temperature,
)
from echinomil.models.aggregators import (
    FeatureMeanMIL,
    GatedAttentionMIL,
    ProbabilityMeanAggregator,
    build_aggregator,
    canonical_aggregator_name,
)
from echinomil.models.checkpoint import (
    load_aggregator_checkpoint,
    load_encoder_checkpoint,
    load_fold_models,
    save_clean_checkpoint,
)
from echinomil.models.encoders import (
    EfficientNetB2Encoder,
    SwinTEncoder,
    build_encoder,
)
from echinomil.models.mamba import MambaStyleMIL
from echinomil.models.partial_mil import (
    PartialFineTuneMIL,
    apply_encoder_delta_state_dict,
    encoder_delta_state_dict,
    frozen_encoder_state_sha256,
)
from echinomil.models.set_transformer import SetTransformerMIL


class TestEncoders:
    def test_swin_t_769d_outputs_and_spatial_tokens(self) -> None:
        enc = SwinTEncoder(pretrained=False, dropout=0.35).eval()
        x = torch.randn(2, 3, 224, 224)

        logits, emb = enc.forward_features(x)
        assert logits.shape == (2, 2)
        assert emb.shape == (2, 768)

        feats_769 = enc.extract_769_features(x)
        assert feats_769.shape == (2, 769)
        expected_prob = torch.softmax(logits, dim=1)[:, 1]
        assert torch.allclose(feats_769[:, :768], emb, atol=1e-6)
        assert torch.allclose(feats_769[:, 768], expected_prob, atol=1e-6)

        sp_out = enc.forward_with_spatial_tokens(x, detach_tokens=True, requires_grad=True)
        assert sp_out["spatial_tokens"].shape == (2, 768, 7, 7)
        assert sp_out["spatial_tokens"].requires_grad is True
        assert sp_out["bag_features"].shape == (2, 769)

        # Freeze/unfreeze backbone keeps head trainable
        enc.set_backbone_requires_grad(False)
        backbone_params, head_params = enc.param_groups()
        assert all(not p.requires_grad for p in backbone_params)
        assert all(p.requires_grad for p in head_params)

    def test_efficientnet_b2_1409d_outputs(self) -> None:
        enc = build_encoder("efficientnet_b2", pretrained=False, dropout=0.30).eval()
        assert isinstance(enc, EfficientNetB2Encoder) or enc.backbone_name == "efficientnet_b2"
        assert enc.embed_dim == 1408
        assert enc.feature_dim == 1409
        assert enc.input_size == 384

        x = torch.randn(2, 3, 384, 384)
        logits, emb = enc.forward_features(x)
        feats_1409 = enc.extract_769_features(x)
        assert logits.shape == (2, 2)
        assert emb.shape == (2, 1408)
        assert feats_1409.shape == (2, 1409)
        assert torch.allclose(feats_1409[:, 1408], torch.softmax(logits, dim=1)[:, 1], atol=1e-6)


class TestAggregators:
    @pytest.mark.parametrize(
        "method_name,expected_cls",
        [
            ("gated_attention", GatedAttentionMIL),
            ("vanilla_attention", GatedAttentionMIL),
            ("feature_mean", FeatureMeanMIL),
            ("embedding_mean", FeatureMeanMIL),
            ("probability_mean", ProbabilityMeanAggregator),
            ("prob_mean", ProbabilityMeanAggregator),
            ("set_transformer", SetTransformerMIL),
            ("mamba_style", MambaStyleMIL),
        ],
    )
    def test_all_aggregators_variable_bag_sizes(self, method_name: str, expected_cls: type) -> None:
        agg = build_aggregator(method_name, input_dim=769).eval()
        assert isinstance(agg, expected_cls)

        for n_inst in (1, 5):
            torch.manual_seed(44 + n_inst)
            bag = torch.randn(n_inst, 769)
            bag[:, -1] = torch.linspace(0.15, 0.85, n_inst)

            with torch.no_grad():
                logits, weights = agg(bag, return_attention=True)
                logits_only = agg(bag, return_attention=False)
            assert logits.shape == (2,)
            assert logits_only.shape == (2,)
            assert torch.allclose(logits, logits_only, atol=1e-6)
            assert weights.shape == (n_inst,)
            assert torch.all(weights >= 0.0)
            assert float(weights.detach().sum()) == pytest.approx(1.0, abs=1e-5)

    def test_vanilla_attention_alias_and_prob_mean_exactness(self) -> None:
        assert canonical_aggregator_name("vanilla_attention") == "gated_attention"
        assert canonical_aggregator_name("embedding_mean") == "feature_mean"
        assert canonical_aggregator_name("prob_mean") == "probability_mean"

        prob_agg = ProbabilityMeanAggregator(input_dim=769)
        bag = torch.zeros(4, 769)
        bag[:, -1] = torch.tensor([0.2, 0.4, 0.6, 0.8])
        logits, weights = prob_agg(bag)
        probs = torch.softmax(logits, dim=0)
        assert float(probs[1]) == pytest.approx(0.5, abs=1e-6)
        assert torch.allclose(weights, torch.full((4,), 0.25))

    def test_mamba_permutation_invariance_under_prob_ordering(self) -> None:
        torch.manual_seed(11)
        mamba = MambaStyleMIL(input_dim=769, hidden_dim=64, d_state=8, order_by_prob=True).eval()
        bag = torch.randn(5, 769)
        bag[:, -1] = torch.tensor([0.9, 0.1, 0.6, 0.3, 0.8])

        perm = torch.tensor([2, 0, 4, 1, 3])
        logits_orig, w_orig = mamba(bag)
        logits_perm, w_perm = mamba(bag[perm])
        assert torch.allclose(logits_orig, logits_perm, atol=1e-5)
        assert torch.allclose(w_orig[perm], w_perm, atol=1e-5)


class TestPartialFinetuneAndCheckpoints:
    @pytest.mark.parametrize("variant", ["last_block", "last_stage"])
    def test_partial_finetune_mil_scope_and_frozen_hash(self, variant: str) -> None:
        enc = SwinTEncoder(pretrained=False)
        agg = GatedAttentionMIL(input_dim=769, hidden_dim=64, attn_dim=32)
        model = PartialFineTuneMIL(enc, agg, variant=variant, max_frames_per_forward=2)
        optimizer, audit = model.build_optimizer(encoder_lr=5e-6, aggregator_lr=1e-4)

        assert audit["variant"] == variant
        assert audit["encoder_trainable_parameters"] > 0
        assert not any(p.requires_grad for p in enc.backbone.head.parameters())

        frozen_before = frozen_encoder_state_sha256(enc, audit["encoder_trainable_names"])
        model.set_train_mode()
        images = torch.randn(3, 3, 224, 224)
        fixed_probs = torch.tensor([0.2, 0.6, 0.8])
        logits, weights = model(images, fixed_probs=fixed_probs)
        assert logits.shape == (2,)
        assert weights.shape == (3,)

        loss = torch.nn.functional.cross_entropy(logits.unsqueeze(0), torch.tensor([1]))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Frozen Swin-T parameters must remain bit-for-bit unchanged
        frozen_after = frozen_encoder_state_sha256(enc, audit["encoder_trainable_names"])
        assert frozen_before == frozen_after

        # Delta state extraction and strict overlay
        delta = encoder_delta_state_dict(enc, audit["encoder_trainable_names"])
        enc_clone = SwinTEncoder(pretrained=False)
        apply_encoder_delta_state_dict(enc_clone, delta, audit["encoder_trainable_names"])

    def test_clean_checkpoint_roundtrip_and_fold_loader(self, tmp_path: Path) -> None:
        enc_dir = tmp_path / "encoders"
        agg_dir = tmp_path / "aggregators"

        enc_ref = SwinTEncoder(pretrained=False).eval()
        agg_ref = GatedAttentionMIL(input_dim=769, hidden_dim=128, attn_dim=64).eval()
        enc_path = save_clean_checkpoint(
            enc_dir / "fold_0" / "best_model.pth",
            enc_ref,
            metadata={
                "fold_id": 0,
                "epoch": 3,
                "val_auc": 0.85,
                "local_path": "/private/secret/path.csv",
                "drive_note": chr(67) + ":/private/secret.csv",
            },
            inference_only=True,
        )
        agg_path = save_clean_checkpoint(
            agg_dir / "fold_0" / "fold_0_best_aggregator.pth",
            agg_ref,
            metadata={"fold_id": 0, "aggregator_method": "gated_attention", "input_dim": 769},
            inference_only=True,
        )

        # Ensure sensitive local paths and optimizer state were stripped
        raw_ckpt = torch.load(enc_path, map_location="cpu", weights_only=False)
        assert "optimizer_state_dict" not in raw_ckpt
        assert "local_path" not in raw_ckpt["metadata"]
        assert "drive_note" not in raw_ckpt["metadata"]

        enc_loaded, enc_meta = load_encoder_checkpoint(enc_path, device="cpu")
        agg_loaded, agg_meta = load_aggregator_checkpoint(agg_path, device="cpu")
        assert enc_meta["backbone"] == "swin_t"
        assert agg_meta["aggregator_method"] == "gated_attention"

        x = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            assert torch.allclose(enc_ref(x), enc_loaded(x), atol=1e-6)
            bag = enc_ref.extract_769_features(x)
            l1, w1 = agg_ref(bag)
            l2, w2 = agg_loaded(bag)
            assert torch.allclose(l1, l2, atol=1e-6)
            assert torch.allclose(w1, w2, atol=1e-6)

        temps_path = save_temperatures({0: 2.25}, tmp_path / "temperatures.json")
        fold_models = load_fold_models(enc_dir, agg_dir, temperatures=temps_path, device="cpu")
        assert len(fold_models) == 1
        assert fold_models[0].temperature == pytest.approx(2.25)


class TestTemperatureScaling:
    def test_fit_temperature_reduces_nll_on_overconfident_logits(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(44)
        n = 200
        labels = np.array([0] * (n // 2) + [1] * (n // 2), dtype=np.int64)
        # Overconfident logits (large scale with occasional label flips) -> T > 1 must reduce NLL
        signal = np.where(labels == 1, 1.0, -1.0)
        noisy_margin = signal + rng.normal(0.0, 1.1, size=n)
        overconf_logits = np.column_stack([-4.5 * noisy_margin, 4.5 * noisy_margin])

        t_fitted = fit_temperature(overconf_logits, labels)
        assert t_fitted > 1.5

        cal = calibrate_fold_logits(
            val_logits=overconf_logits[:120],
            val_labels=labels[:120],
            test_logits=overconf_logits[120:],
            test_labels=labels[120:],
            preserve_order=True,
        )
        assert cal["val_nll_calibrated"] < cal["val_nll_raw"]
        assert cal["test_nll_calibrated"] < cal["test_nll_raw"]

        # Verify apply_temperature, softmax_with_temperature, and monotonic order preservation
        scaled = apply_temperature(overconf_logits[:5], temperature=t_fitted)
        assert np.allclose(scaled, overconf_logits[:5] / t_fitted)
        probs = softmax_with_temperature(overconf_logits[:5], temperature=t_fitted)
        assert np.allclose(probs.sum(axis=1), 1.0)

        ordered = preserve_raw_probability_order([0.1, 0.5, 0.9], [0.2, 0.2, 0.8])
        assert ordered[0] < ordered[1] < ordered[2]

        # Five-fold ensemble averaging and JSON temperature persistence
        fold_logits = [np.array([[0.0, 2.0], [2.0, 0.0]]) for _ in range(5)]
        temps = [2.887203, 2.042267, 2.102240, 2.036165, 25.811550]
        ens = ensemble_calibrated_probabilities(fold_logits, temps, threshold=0.5)
        assert ens["predicted_class"] == ["CE", "AE"]
        assert len(ens["ensemble_ce_prob"]) == 2

        t_json = save_temperatures(temps, tmp_path / "temps.json")
        loaded = load_cal_temperatures(t_json)
        assert [loaded[i] for i in range(5)] == pytest.approx(temps, rel=1e-6)


class TestEchinoMILPredictor:
    def test_predictor_static_video_and_manifest_inference(
        self,
        synthetic_cohort: dict,
        swin_fold_models: list,
        tmp_path: Path,
    ) -> None:
        import csv

        from echinomil.inference.predictor import EchinoMILPredictor

        predictor = EchinoMILPredictor(
            fold_models=swin_fold_models,
            device="cpu",
            strict_fp32=True,
            threshold=0.5,
        )

        # 1) Static image directory prediction
        cohort_dir = Path(synthetic_cohort["output_dir"])
        first_patient_dir = sorted((cohort_dir / "static_images").iterdir())[0]
        static_res = predictor.predict_static_images(first_patient_dir, apply_roi=True, patient_id=first_patient_dir.name)
        assert static_res["modality"] == "static"
        assert static_res["n_images"] >= 2
        assert 0.0 <= static_res["prob_ce"] <= 1.0
        assert static_res["prob_ae"] == pytest.approx(1.0 - static_res["prob_ce"], abs=1e-9)
        assert static_res["pred_class"] in ("AE", "CE")
        assert len(static_res["fold_probs_calibrated"]) == len(swin_fold_models)
        assert len(static_res["attention_weights"]) == static_res["n_images"]
        assert sum(static_res["attention_weights"]) == pytest.approx(1.0, abs=1e-5)

        # 2) Video prediction with deterministic 8-frame sampling
        with Path(synthetic_cohort["video_manifest"]).open("r", encoding="utf-8", newline="") as handle:
            vid_row = next(csv.DictReader(handle))
        vid_path = cohort_dir / vid_row["video_path"]
        video_res = predictor.predict_videos(vid_path, budget=8, patient_id=vid_row["patient_id"])
        assert video_res["modality"] == "video"
        assert 1 <= video_res["n_images"] <= 8
        assert 0.0 <= video_res["prob_ce"] <= 1.0
        assert sum(video_res["attention_weights"]) == pytest.approx(1.0, abs=1e-5)

        # 3) Batch manifest CSV export & checkpoint-dir reload roundtrip
        pred_csv = tmp_path / "preds.csv"
        attn_csv = tmp_path / "attn.csv"
        manifest_preds = predictor.predict_manifest(
            synthetic_cohort["video_manifest"],
            modality="video",
            budget=4,
            base_dir=cohort_dir,
            output_csv=pred_csv,
            attention_csv=attn_csv,
        )
        assert len(manifest_preds) == synthetic_cohort["n_video_patients"]
        assert pred_csv.is_file()
        assert attn_csv.is_file()

        # Save checkpoints under unified checkpoint_dir layout and reload via from_checkpoint_dir
        ckpt_dir = tmp_path / "ckpt_bundle"
        temps_map = {}
        for fm in swin_fold_models:
            save_clean_checkpoint(
                ckpt_dir / "encoders" / f"fold_{fm.fold_id}" / "best_model.pth",
                fm.encoder,
                metadata={"fold_id": fm.fold_id},
            )
            save_clean_checkpoint(
                ckpt_dir / "aggregators" / f"fold_{fm.fold_id}" / f"fold_{fm.fold_id}_best_aggregator.pth",
                fm.aggregator,
                metadata={"fold_id": fm.fold_id, "aggregator_method": "gated_attention", "input_dim": 769},
            )
            temps_map[fm.fold_id] = fm.temperature
        save_temperatures(temps_map, ckpt_dir / "temperatures.json")

        reloaded = EchinoMILPredictor.from_checkpoint_dir(ckpt_dir, device="cpu", strict_fp32=True)
        static_res_2 = reloaded.predict_static_images(first_patient_dir, apply_roi=True, patient_id=first_patient_dir.name)
        assert static_res_2["prob_ce"] == pytest.approx(static_res["prob_ce"], abs=1e-6)
        assert static_res_2["attention_weights"] == pytest.approx(static_res["attention_weights"], abs=1e-6)
