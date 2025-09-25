"""JAX Inference Engine - High-performance LLM inference with JAX and Flax."""

from jax_inference_engine.core.engine import InferenceEngine
from jax_inference_engine.core.config import EngineConfig, ModelConfig, ServingConfig

__version__ = "0.1.0"
__author__ = "JAX Inference Engine Team"

__all__ = [
    "InferenceEngine",
    "EngineConfig",
    "ModelConfig",
    "ServingConfig",
]