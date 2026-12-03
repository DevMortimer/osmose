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

__version__ = "0.1.0"

__all__ = [
    "OsmoseStreamer",
    "StepMetrics",
    "StreamTelemetry",
    "TiledTransformerEngine",
    "adapt_hf_model",
    "dequantize_4bit_weight",
    "detect_flash_backend",
    "run_attention_bshd",
    "run_tiled_streamed_fwd_bwd",
    "wrap_model",
]
