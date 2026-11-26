"""Model architectures, MIL aggregators, partial fine-tuning, and checkpoint I/O."""

from __future__ import annotations

from echinomil.models.aggregators import (
    AttentionAggregator,
    FeatureMeanMIL,
    GatedAttentionMIL,
    MeanPoolingAggregator,
    ProbabilityMeanAggregator,
    build_aggregator,
    canonical_aggregator_name,
)
from echinomil.models.checkpoint import (
    FoldModel,
    load_aggregator_checkpoint,
    load_encoder_checkpoint,
    load_fold_models,
    load_temperatures,
    save_clean_checkpoint,
)
from echinomil.models.encoders import (
    SUPPORTED_BACKBONES,
    EchinoEncoder,
    EfficientNetB2Encoder,
    SwinTEncoder,
    build_encoder,
)
from echinomil.models.mamba import (
    MambaMILAggregator,
    MambaStyleMIL,
    SelectiveSSM,
    order_bag_by_image_prob,
)
from echinomil.models.partial_mil import (
    PARTIAL_FINETUNE_VARIANTS,
    PartialFineTuneMIL,
    apply_encoder_delta_state_dict,
    canonical_partial_variant,
    configure_swin_trainable_scope,
    encoder_delta_state_dict,
    frozen_encoder_state_sha256,
)
from echinomil.models.set_transformer import (
    ISAB,
    PMA,
    MultiheadAttentionBlock,
    SetTransformerAggregator,
    SetTransformerMIL,
)

__all__ = [
    "AttentionAggregator",
    "EchinoEncoder",
    "EfficientNetB2Encoder",
    "FeatureMeanMIL",
    "FoldModel",
    "GatedAttentionMIL",
    "ISAB",
    "MambaMILAggregator",
    "MambaStyleMIL",
    "MeanPoolingAggregator",
    "MultiheadAttentionBlock",
    "PARTIAL_FINETUNE_VARIANTS",
    "PMA",
    "PartialFineTuneMIL",
    "ProbabilityMeanAggregator",
    "SUPPORTED_BACKBONES",
    "SelectiveSSM",
    "SetTransformerAggregator",
    "SetTransformerMIL",
    "SwinTEncoder",
    "apply_encoder_delta_state_dict",
    "build_aggregator",
    "build_encoder",
    "canonical_aggregator_name",
    "canonical_partial_variant",
    "configure_swin_trainable_scope",
    "encoder_delta_state_dict",
    "frozen_encoder_state_sha256",
    "load_aggregator_checkpoint",
    "load_encoder_checkpoint",
    "load_fold_models",
    "load_temperatures",
    "order_bag_by_image_prob",
    "save_clean_checkpoint",
]
