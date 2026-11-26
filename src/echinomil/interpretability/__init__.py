"""Patient-level interpretability: end-to-end Swin-T Grad-CAM and attention summaries."""

from echinomil.interpretability.attention import (
    compute_attention_concentration,
    save_attention_contact_sheet,
)
from echinomil.interpretability.gradcam import (
    DEFAULT_ACTIVE_THRESHOLD,
    DEFAULT_MARGIN_PX,
    DEFAULT_MIN_ACTIVE_PIXELS,
    compute_active_sector_concentration,
    compute_bag_e2e_gradcam,
    compute_bag_e2e_gradcam_with_metadata,
    overlay_gradcam_heatmap,
    save_gradcam_overlay,
)

__all__ = [
    "DEFAULT_ACTIVE_THRESHOLD",
    "DEFAULT_MARGIN_PX",
    "DEFAULT_MIN_ACTIVE_PIXELS",
    "compute_active_sector_concentration",
    "compute_attention_concentration",
    "compute_bag_e2e_gradcam",
    "compute_bag_e2e_gradcam_with_metadata",
    "overlay_gradcam_heatmap",
    "save_attention_contact_sheet",
    "save_gradcam_overlay",
]
