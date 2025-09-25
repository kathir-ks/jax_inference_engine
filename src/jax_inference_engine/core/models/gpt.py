"""GPT model implementation."""

import jax.numpy as jnp
from flax import nnx
from typing import Dict, Any, Optional

from jax_inference_engine.core.config import ModelConfig
from jax_inference_engine.core.models.base import BaseLanguageModel


class GPTModel(BaseLanguageModel):
    """GPT-style language model implementation."""

    def __init__(
        self,
        config: ModelConfig,
        *,
        rngs: nnx.Rngs,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
    ):
        # Ensure GPT-specific configuration
        config.architecture = "gpt"
        if config.position_embedding_type == "rope":
            config.position_embedding_type = "learned"  # GPT uses learned positions
        if config.num_key_value_heads is None:
            config.num_key_value_heads = config.num_heads  # GPT doesn't use GQA

        super().__init__(config, rngs=rngs, dtype=dtype, param_dtype=param_dtype)

    def get_architecture_name(self) -> str:
        """Get the architecture name for this model."""
        return "gpt"

    @classmethod
    def from_pretrained_config(
        cls,
        pretrained_config: Dict[str, Any],
        rngs: nnx.Rngs,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
    ) -> "GPTModel":
        """Create GPT model from pretrained configuration (e.g., HuggingFace config)."""

        # Map common HuggingFace GPT config keys to our config
        config = ModelConfig(
            name=pretrained_config.get("_name_or_path", "gpt"),
            architecture="gpt",
            vocab_size=pretrained_config.get("vocab_size", 50257),
            hidden_size=pretrained_config.get("n_embd", 768),
            num_layers=pretrained_config.get("n_layer", 12),
            num_heads=pretrained_config.get("n_head", 12),
            num_key_value_heads=pretrained_config.get("n_head", 12),  # GPT doesn't use GQA
            intermediate_size=pretrained_config.get("n_inner") or (4 * pretrained_config.get("n_embd", 768)),
            max_position_embeddings=pretrained_config.get("n_positions", 1024),
            attention_dropout=pretrained_config.get("attn_pdrop", 0.0),
            hidden_dropout=pretrained_config.get("resid_pdrop", 0.0),
            layer_norm_eps=pretrained_config.get("layer_norm_epsilon", 1e-5),
            use_bias=True,  # GPT typically uses bias
            position_embedding_type="learned",
            dtype=dtype.name if hasattr(dtype, 'name') else str(dtype),
            param_dtype=param_dtype.name if hasattr(param_dtype, 'name') else str(param_dtype),
            bos_token_id=pretrained_config.get("bos_token_id", 50256),
            eos_token_id=pretrained_config.get("eos_token_id", 50256),
            pad_token_id=pretrained_config.get("pad_token_id"),
        )

        return cls(config, rngs=rngs, dtype=dtype, param_dtype=param_dtype)


def create_gpt2_config() -> ModelConfig:
    """Create configuration for GPT-2 model."""
    return ModelConfig(
        name="gpt2",
        architecture="gpt",
        vocab_size=50257,
        hidden_size=768,
        num_layers=12,
        num_heads=12,
        num_key_value_heads=12,
        intermediate_size=3072,
        max_position_embeddings=1024,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        layer_norm_eps=1e-5,
        use_bias=True,
        position_embedding_type="learned",
        dtype="bfloat16",
        param_dtype="bfloat16",
        bos_token_id=50256,
        eos_token_id=50256,
        pad_token_id=50256,
    )


def create_gpt2_medium_config() -> ModelConfig:
    """Create configuration for GPT-2 Medium model."""
    config = create_gpt2_config()
    config.name = "gpt2-medium"
    config.hidden_size = 1024
    config.num_layers = 24
    config.num_heads = 16
    config.num_key_value_heads = 16
    config.intermediate_size = 4096
    return config


def create_gpt2_large_config() -> ModelConfig:
    """Create configuration for GPT-2 Large model."""
    config = create_gpt2_config()
    config.name = "gpt2-large"
    config.hidden_size = 1280
    config.num_layers = 36
    config.num_heads = 20
    config.num_key_value_heads = 20
    config.intermediate_size = 5120
    return config


def create_gpt2_xl_config() -> ModelConfig:
    """Create configuration for GPT-2 XL model."""
    config = create_gpt2_config()
    config.name = "gpt2-xl"
    config.hidden_size = 1600
    config.num_layers = 48
    config.num_heads = 25
    config.num_key_value_heads = 25
    config.intermediate_size = 6400
    return config