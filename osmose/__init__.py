"""osmose: train one very long sequence on one GPU by streaming layer activations through pinned host RAM."""

from .streamer import (
    OsmoseStreamer,
    StreamTelemetry,
    adapt_hf_model,
    dequantize_4bit_weight,
    detect_flash_backend,
    run_attention_bshd,
)
from .tiled import StepMetrics, TiledTransformerEngine, run_tiled_streamed_fwd_bwd, wrap_model
from .v2 import BudgetReport, preflight_budget, run_v2_tiled_fwd_bwd

__version__ = "0.2.0"

__all__ = [
    "BudgetReport",
    "OsmoseStreamer",
    "StepMetrics",
    "StreamTelemetry",
    "TiledTransformerEngine",
    "adapt_hf_model",
    "dequantize_4bit_weight",
    "detect_flash_backend",
    "preflight_budget",
    "run_attention_bshd",
    "run_tiled_streamed_fwd_bwd",
    "run_v2_tiled_fwd_bwd",
    "wrap_model",
]
