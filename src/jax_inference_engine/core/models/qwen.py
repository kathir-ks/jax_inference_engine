"""Qwen model implementation."""

import jax.numpy as jnp
from flax import nnx
from typing import Dict, Any, Optional

from jax_inference_engine.core.config import ModelConfig
from jax_inference_engine.core.models.base import BaseLanguageModel


class QwenModel(BaseLanguageModel):
    """Qwen-style language model implementation."""

    def __init__(
        self,
        config: ModelConfig,
        *,
        rngs: nnx.Rngs,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
    ):
        # Ensure Qwen-specific configuration
        config.architecture = "qwen"
        if config.position_embedding_type != "rope":
            config.position_embedding_type = "rope"  # Qwen uses RoPE
        config.use_bias = False  # Qwen doesn't use bias

        super().__init__(config, rngs=rngs, dtype=dtype, param_dtype=param_dtype)

    def get_architecture_name(self) -> str:
        """Get the architecture name for this model."""
        return "qwen"

    @classmethod
    def from_pretrained_config(
        cls,
        pretrained_config: Dict[str, Any],
        rngs: nnx.Rngs,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
    ) -> "QwenModel":
        """Create Qwen model from pretrained configuration (e.g., HuggingFace config)."""

        # Map common HuggingFace Qwen config keys to our config
        config = ModelConfig(
            name=pretrained_config.get("_name_or_path", "qwen"),
            architecture="qwen",
            vocab_size=pretrained_config.get("vocab_size", 151936),
            hidden_size=pretrained_config.get("hidden_size", 4096),
            num_layers=pretrained_config.get("num_hidden_layers", 32),
            num_heads=pretrained_config.get("num_attention_heads", 32),
            num_key_value_heads=pretrained_config.get("num_key_value_heads", 32),
            intermediate_size=pretrained_config.get("intermediate_size", 22016),
            max_position_embeddings=pretrained_config.get("max_position_embeddings", 8192),
            attention_dropout=pretrained_config.get("attention_dropout", 0.0),
            hidden_dropout=pretrained_config.get("hidden_dropout", 0.0),
            layer_norm_eps=pretrained_config.get("rms_norm_eps", 1e-6),
            use_bias=False,  # Qwen doesn't use bias
            position_embedding_type="rope",
            rope_base=pretrained_config.get("rope_theta", 1000000.0),  # Qwen uses higher base
            rope_scaling=pretrained_config.get("rope_scaling"),
            dtype=dtype.name if hasattr(dtype, 'name') else str(dtype),
            param_dtype=param_dtype.name if hasattr(param_dtype, 'name') else str(param_dtype),
            bos_token_id=pretrained_config.get("bos_token_id", 151643),
            eos_token_id=pretrained_config.get("eos_token_id", 151643),
            pad_token_id=pretrained_config.get("pad_token_id", 151643),
        )

        return cls(config, rngs=rngs, dtype=dtype, param_dtype=param_dtype)


def create_qwen_0_5b_config() -> ModelConfig:
    """Create configuration for Qwen 0.5B model."""
    return ModelConfig(
        name="qwen-0.5b",
        architecture="qwen",
        vocab_size=151936,
        hidden_size=1024,
        num_layers=24,
        num_heads=16,
        num_key_value_heads=16,
        intermediate_size=2816,
        max_position_embeddings=8192,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        layer_norm_eps=1e-6,
        use_bias=False,
        position_embedding_type="rope",
        rope_base=1000000.0,
        dtype="bfloat16",
        param_dtype="bfloat16",
        bos_token_id=151643,
        eos_token_id=151643,
        pad_token_id=151643,
    )


def create_qwen_1_8b_config() -> ModelConfig:
    """Create configuration for Qwen 1.8B model."""
    config = create_qwen_0_5b_config()
    config.name = "qwen-1.8b"
    config.hidden_size = 2048
    config.num_layers = 24
    config.num_heads = 16
    config.num_key_value_heads = 16
    config.intermediate_size = 5504
    return config


def create_qwen_7b_config() -> ModelConfig:
    """Create configuration for Qwen 7B model."""
    return ModelConfig(
        name="qwen-7b",
        architecture="qwen",
        vocab_size=151936,
        hidden_size=4096,
        num_layers=32,
        num_heads=32,
        num_key_value_heads=32,
        intermediate_size=11008,
        max_position_embeddings=8192,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        layer_norm_eps=1e-6,
        use_bias=False,
        position_embedding_type="rope",
        rope_base=1000000.0,
        dtype="bfloat16",
        param_dtype="bfloat16",
        bos_token_id=151643,
        eos_token_id=151643,
        pad_token_id=151643,
    )


def create_qwen_14b_config() -> ModelConfig:
    """Create configuration for Qwen 14B model."""
    config = create_qwen_7b_config()
    config.name = "qwen-14b"
    config.hidden_size = 5120
    config.num_layers = 40
    config.num_heads = 40
    config.num_key_value_heads = 40
    config.intermediate_size = 13696
    return config


def create_qwen_72b_config() -> ModelConfig:
    """Create configuration for Qwen 72B model."""
    config = create_qwen_7b_config()
    config.name = "qwen-72b"
    config.hidden_size = 8192
    config.num_layers = 80
    config.num_heads = 64
    config.num_key_value_heads = 64
    config.intermediate_size = 24576
    return config


def create_qwen2_0_5b_config() -> ModelConfig:
    """Create configuration for Qwen 2 0.5B model."""
    config = create_qwen_0_5b_config()
    config.name = "qwen2-0.5b"
    config.max_position_embeddings = 32768  # Qwen 2 has longer context
    return config


def create_qwen2_1_5b_config() -> ModelConfig:
    """Create configuration for Qwen 2 1.5B model."""
    config = create_qwen_1_8b_config()
    config.name = "qwen2-1.5b"
    config.hidden_size = 1536
    config.num_layers = 28
    config.num_heads = 12
    config.num_key_value_heads = 2  # GQA
    config.intermediate_size = 8960
    config.max_position_embeddings = 32768
    return config


def create_qwen2_7b_config() -> ModelConfig:
    """Create configuration for Qwen 2 7B model."""
    config = create_qwen_7b_config()
    config.name = "qwen2-7b"
    config.num_heads = 32
    config.num_key_value_heads = 4  # GQA
    config.intermediate_size = 11008
    config.max_position_embeddings = 32768
    return config


def create_qwen2_72b_config() -> ModelConfig:
    """Create configuration for Qwen 2 72B model."""
    config = create_qwen_72b_config()
    config.name = "qwen2-72b"
    config.num_heads = 64
    config.num_key_value_heads = 8  # GQA
    config.intermediate_size = 29568
    config.max_position_embeddings = 32768
    return config


def create_qwen25_0_5b_config() -> ModelConfig:
    """Create configuration for Qwen 2.5 0.5B model."""
    config = create_qwen2_0_5b_config()
    config.name = "qwen2.5-0.5b"
    config.vocab_size = 151936
    config.max_position_embeddings = 131072  # Qwen 2.5 supports very long context
    return config


def create_qwen25_7b_config() -> ModelConfig:
    """Create configuration for Qwen 2.5 7B model."""
    config = create_qwen2_7b_config()
    config.name = "qwen2.5-7b"
    config.vocab_size = 151936
    config.max_position_embeddings = 131072
    return config


def create_qwen25_72b_config() -> ModelConfig:
    """Create configuration for Qwen 2.5 72B model."""
    config = create_qwen2_72b_config()
    config.name = "qwen2.5-72b"
    config.vocab_size = 151936
    config.max_position_embeddings = 131072
    return config


def create_qwen3_0_6b_config() -> ModelConfig:
    """Create configuration for Qwen 3 0.6B model."""
    return ModelConfig(
        name="qwen3-0.6b",
        architecture="qwen",
        vocab_size=151936,
        hidden_size=896,
        num_layers=28,
        num_heads=14,
        num_key_value_heads=2,  # GQA
        intermediate_size=4864,
        max_position_embeddings=32768,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        layer_norm_eps=1e-6,
        use_bias=False,
        position_embedding_type="rope",
        rope_base=1000000.0,
        dtype="bfloat16",
        param_dtype="bfloat16",
        bos_token_id=151643,
        eos_token_id=151643,
        pad_token_id=151643,
    )


def create_qwen3_8b_config() -> ModelConfig:
    """Create configuration for Qwen 3 8B model."""
    return ModelConfig(
        name="qwen3-8b",
        architecture="qwen",
        vocab_size=151936,
        hidden_size=4096,
        num_layers=32,
        num_heads = 32,
        num_key_value_heads=8,  # GQA
        intermediate_size=14336,
        max_position_embeddings=32768,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        layer_norm_eps=1e-6,
        use_bias=False,
        position_embedding_type="rope",
        rope_base=1000000.0,
        dtype="bfloat16",
        param_dtype="bfloat16",
        bos_token_id=151643,
        eos_token_id=151643,
        pad_token_id=151643,
    )