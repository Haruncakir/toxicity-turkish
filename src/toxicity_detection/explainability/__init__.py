"""Explainable AI (XAI) attribution, surface-word alignment, and faithfulness evaluation modules."""

from __future__ import annotations

from toxicity_detection.explainability.alignment import (
    SurfaceAlignmentResult,
    SurfaceUnit,
    align_token_scores_to_units,
    reconstruct_masked_text,
    segment_surface_units,
    verify_records_surface_alignment,
)
from toxicity_detection.explainability.faithfulness import (
    compare_xai_methods_bootstrap,
    evaluate_faithfulness_for_attributions,
    evaluate_random_baseline_faithfulness,
)
from toxicity_detection.explainability.gradient_explainer import (
    compute_input_x_gradient,
    compute_integrated_gradients,
)
from toxicity_detection.explainability.shap_explainer import (
    OffsetPreservingTextMasker,
    compute_partition_shap,
    merge_wordpiece_attributions,
)

__all__ = [
    "OffsetPreservingTextMasker",
    "SurfaceAlignmentResult",
    "SurfaceUnit",
    "align_token_scores_to_units",
    "compare_xai_methods_bootstrap",
    "compute_input_x_gradient",
    "compute_integrated_gradients",
    "compute_partition_shap",
    "evaluate_faithfulness_for_attributions",
    "evaluate_random_baseline_faithfulness",
    "merge_wordpiece_attributions",
    "reconstruct_masked_text",
    "segment_surface_units",
    "verify_records_surface_alignment",
]
