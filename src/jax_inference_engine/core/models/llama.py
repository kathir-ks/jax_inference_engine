"""LLaMA model implementation."""

import jax.numpy as jnp
from flax import nnx
from typing import Dict, Any, Optional

from jax_inference_engine.core.config import ModelConfig
from jax_inference_engine.core.models.base import BaseLanguageModel


class LlamaModel(BaseLanguageModel):
    """LLaMA-style language model implementation."""

    def __init__(
        self,
        config: ModelConfig,
        *,
        rngs: nnx.Rngs,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
    ):
        # Ensure LLaMA-specific configuration
        config.architecture = "llama"
        if config.position_embedding_type != "rope":
            config.position_embedding_type = "rope"  # LLaMA uses RoPE
        config.use_bias = False  # LLaMA doesn't use bias

        super().__init__(config, rngs=rngs, dtype=dtype, param_dtype=param_dtype)

    def get_architecture_name(self) -> str:
        """Get the architecture name for this model."""
        return "llama"

    @classmethod
    def from_pretrained_config(
        cls,
        pretrained_config: Dict[str, Any],
        rngs: nnx.Rngs,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
    ) -> "LlamaModel":
        """Create LLaMA model from pretrained configuration (e.g., HuggingFace config)."""

        # Map common HuggingFace LLaMA config keys to our config
        config = ModelConfig(
            name=pretrained_config.get("_name_or_path", "llama"),
            architecture="llama",
            vocab_size=pretrained_config.get("vocab_size", 32000),
            hidden_size=pretrained_config.get("hidden_size", 4096),
            num_layers=pretrained_config.get("num_hidden_layers", 32),
            num_heads=pretrained_config.get("num_attention_heads", 32),
            num_key_value_heads=pretrained_config.get("num_key_value_heads", 32),
            intermediate_size=pretrained_config.get("intermediate_size", 11008),
            max_position_embeddings=pretrained_config.get("max_position_embeddings", 2048),
            attention_dropout=pretrained_config.get("attention_dropout", 0.0),
            hidden_dropout=pretrained_config.get("hidden_dropout", 0.0),
            layer_norm_eps=pretrained_config.get("rms_norm_eps", 1e-6),
            use_bias=False,  # LLaMA doesn't use bias
            position_embedding_type="rope",
            rope_base=pretrained_config.get("rope_theta", 10000.0),
            rope_scaling=pretrained_config.get("rope_scaling"),
            dtype=dtype.name if hasattr(dtype, 'name') else str(dtype),
            param_dtype=param_dtype.name if hasattr(param_dtype, 'name') else str(param_dtype),
            bos_token_id=pretrained_config.get("bos_token_id", 1),
            eos_token_id=pretrained_config.get("eos_token_id", 2),
            pad_token_id=pretrained_config.get("pad_token_id"),
        )

        return cls(config, rngs=rngs, dtype=dtype, param_dtype=param_dtype)


def create_llama_7b_config() -> ModelConfig:
    """Create configuration for LLaMA 7B model."""
    return ModelConfig(
        name="llama-7b",
        architecture="llama",
        vocab_size=32000,
        hidden_size=4096,
        num_layers=32,
        num_heads=32,
        num_key_value_heads=32,
        intermediate_size=11008,
        max_position_embeddings=2048,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        layer_norm_eps=1e-6,
        use_bias=False,
        position_embedding_type="rope",
        rope_base=10000.0,
        dtype="bfloat16",
        param_dtype="bfloat16",
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )


def create_llama_13b_config() -> ModelConfig:
    """Create configuration for LLaMA 13B model."""
    config = create_llama_7b_config()
    config.name = "llama-13b"
    config.hidden_size = 5120
    config.num_layers = 40
    config.num_heads = 40
    config.num_key_value_heads = 40
    config.intermediate_size = 13824
    return config


def create_llama_30b_config() -> ModelConfig:
    """Create configuration for LLaMA 30B model."""
    config = create_llama_7b_config()
    config.name = "llama-30b"
    config.hidden_size = 6656
    config.num_layers = 60
    config.num_heads = 52
    config.num_key_value_heads = 52
    config.intermediate_size = 17920
    return config


def create_llama_65b_config() -> ModelConfig:
    """Create configuration for LLaMA 65B model."""
    config = create_llama_7b_config()
    config.name = "llama-65b"
    config.hidden_size = 8192
    config.num_layers = 80
    config.num_heads = 64
    config.num_key_value_heads = 64
    config.intermediate_size = 22016
    return config


def create_llama2_7b_config() -> ModelConfig:
    """Create configuration for LLaMA 2 7B model."""
    config = create_llama_7b_config()
    config.name = "llama2-7b"
    config.max_position_embeddings = 4096
    return config


def create_llama2_13b_config() -> ModelConfig:
    """Create configuration for LLaMA 2 13B model."""
    config = create_llama_13b_config()
    config.name = "llama2-13b"
    config.max_position_embeddings = 4096
    return config


def create_llama2_70b_config() -> ModelConfig:
    """Create configuration for LLaMA 2 70B model with GQA."""
    return ModelConfig(
        name="llama2-70b",
        architecture="llama",
        vocab_size=32000,
        hidden_size=8192,
        num_layers=80,
        num_heads=64,
        num_key_value_heads=8,  # GQA: 8 key-value heads for 64 query heads
        intermediate_size=28672,
        max_position_embeddings=4096,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        layer_norm_eps=1e-5,
        use_bias=False,
        position_embedding_type="rope",
        rope_base=10000.0,
        dtype="bfloat16",
        param_dtype="bfloat16",
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )


def create_code_llama_7b_config() -> ModelConfig:
    """Create configuration for Code Llama 7B model."""
    config = create_llama2_7b_config()
    config.name = "code-llama-7b"
    config.max_position_embeddings = 16384  # Code Llama has longer context
    config.rope_base = 1000000.0  # Higher RoPE base for longer sequences
    return config