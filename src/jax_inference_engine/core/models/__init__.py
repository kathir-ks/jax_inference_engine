"""Model implementations for different architectures."""

from jax_inference_engine.core.models.base import BaseLanguageModel
from jax_inference_engine.core.models.gpt import GPTModel
from jax_inference_engine.core.models.llama import LlamaModel
from jax_inference_engine.core.models.qwen import QwenModel

__all__ = [
    "BaseLanguageModel",
    "GPTModel",
    "LlamaModel",
    "QwenModel",
]


def get_model_class(architecture: str):
    """Get model class by architecture name."""
    models = {
        "gpt": GPTModel,
        "llama": LlamaModel,
        "qwen": QwenModel,
    }

    if architecture not in models:
        raise ValueError(f"Unknown architecture: {architecture}. Supported: {list(models.keys())}")

    return models[architecture]