"""Training pipelines for EchinoMIL Stage-1 encoders, Stage-2 MIL aggregators, and partial fine-tuning."""

from .partial_finetune import (
    PartialFinetuneConfig,
    train_partial_mil_cv,
    train_partial_mil_fold,
)
from .stage1_encoder import (
    Stage1Config,
    extract_encoder_features,
    train_stage1_cv,
    train_stage1_fold,
)
from .stage2_aggregator import (
    Stage2Config,
    load_feature_bags,
    order_bag_frames,
    train_stage2_cv,
    train_stage2_fold,
)

__all__ = [
    "PartialFinetuneConfig",
    "Stage1Config",
    "Stage2Config",
    "extract_encoder_features",
    "load_feature_bags",
    "order_bag_frames",
    "train_partial_mil_cv",
    "train_partial_mil_fold",
    "train_stage1_cv",
    "train_stage1_fold",
    "train_stage2_cv",
    "train_stage2_fold",
]
