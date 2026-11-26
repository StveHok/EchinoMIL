"""End-to-end CLI integration smoke test executing scripts/run_smoke_demo.py."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SMOKE_SCRIPT = REPO_ROOT / "scripts" / "run_smoke_demo.py"


def test_cli_smoke_demo_end_to_end(tmp_path: Path) -> None:
    """Run the full 10-stage offline synthetic smoke demo via CLI and verify all outputs."""
    out_dir = tmp_path / "smoke_demo_out"
    cmd = [
        sys.executable,
        str(SMOKE_SCRIPT),
        "--output-dir",
        str(out_dir),
        "--pretrained",
        "false",
        "--n-patients",
        "20",
        "--n-video-patients",
        "4",
        "--seed",
        "44",
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"run_smoke_demo.py failed (exit {proc.returncode})\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )

    report_path = out_dir / "smoke_demo_report.json"
    assert report_path.is_file()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["status"] == "passed"
    assert report["splits"]["num_folds"] == 5
    assert report["splits"]["n_patients"] == 20
    assert report["gradcam"]["cam_shape"][1:] == [224, 224]
    assert report["gradcam"]["cam_max"] > 0.99

    # Verify key artifacts from all 10 pipeline stages
    expected_artifacts = [
        out_dir / "01_synthetic_data" / "static_manifest.csv",
        out_dir / "01_synthetic_data" / "video_manifest.csv",
        out_dir / "02_roi_dedup" / "roi_manifest.csv",
        out_dir / "03_splits" / "cv_splits.csv",
        out_dir / "04_video_sampling" / "video_sampling_check.json",
        out_dir / "05_stage1_swin_t" / "oof_image_predictions.csv",
        out_dir / "05_stage1_swin_t" / "fold_0" / "features.npz",
        out_dir / "06_stage2_gated_attention" / "temperatures.json",
        out_dir / "06_stage2_gated_attention" / "oof_predictions.csv",
        out_dir / "07_ablations" / "set_transformer" / "oof_predictions.csv",
        out_dir / "07_ablations" / "mamba_style" / "oof_predictions.csv",
        out_dir / "07_ablations" / "partial_finetune_last_block" / "fold_0" / "fold_0_best_partial.pth",
        out_dir / "07_ablations" / "partial_finetune_last_block" / "fold_0" / "fold_results.json",
        out_dir / "08_inference" / "static_ensemble_predictions.csv",
        out_dir / "08_inference" / "static_ensemble_attention.csv",
        out_dir / "09_evaluation" / "evaluation_summary.json",
        out_dir / "10_gradcam" / "gradcam_summary.json",
    ]
    for artifact in expected_artifacts:
        assert artifact.is_file(), f"Missing expected smoke demo artifact: {artifact}"

    gradcam_pngs = list((out_dir / "10_gradcam").glob("*_gradcam.png"))
    contact_sheets = list((out_dir / "10_gradcam").glob("*_contact_sheet.png"))
    assert len(gradcam_pngs) >= 1
    assert len(contact_sheets) == 1
