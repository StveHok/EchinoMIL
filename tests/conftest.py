"""Shared pytest fixtures for the EchinoMIL test suite."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from echinomil.data.synthetic import generate_synthetic_cohort
from echinomil.models.aggregators import GatedAttentionMIL
from echinomil.models.checkpoint import FoldModel
from echinomil.models.encoders import SwinTEncoder
from echinomil.utils import seed_everything


@pytest.fixture(scope="session")
def synthetic_cohort(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Generate a compact reproducible synthetic ultrasound static + video cohort."""
    out_dir = tmp_path_factory.mktemp("synthetic_cohort")
    return generate_synthetic_cohort(
        out_dir,
        n_patients=20,
        min_frames=2,
        max_frames=4,
        n_video_patients=4,
        video_frames=36,
        video_fps=15.0,
        width=240,
        height=180,
        seed=44,
    )


@pytest.fixture(scope="module")
def swin_fold_models() -> list[FoldModel]:
    """Create two randomly initialized Swin-T + GatedAttentionMIL FoldModels on CPU."""
    seed_everything(44, deterministic=False)
    models: list[FoldModel] = []
    for fold_id, temp in ((0, 1.8), (1, 2.4)):
        torch.manual_seed(100 + fold_id)
        encoder = SwinTEncoder(pretrained=False, dropout=0.35).eval()
        aggregator = GatedAttentionMIL(input_dim=769, hidden_dim=256, attn_dim=128, dropout=0.25).eval()
        models.append(
            FoldModel(
                fold_id=fold_id,
                encoder=encoder,
                aggregator=aggregator,
                temperature=temp,
                backbone_name="swin_t",
                input_size=224,
                aggregator_method="gated_attention",
            )
        )
    return models


@pytest.fixture
def synthetic_rgb_frame() -> np.ndarray:
    """Create a deterministic 320x240 synthetic ultrasound-like RGB frame with border ticks."""
    from echinomil.data.synthetic import generate_synthetic_ultrasound_frame

    rng = np.random.default_rng(12345)
    return generate_synthetic_ultrasound_frame(rng, label=1, width=320, height=240)
