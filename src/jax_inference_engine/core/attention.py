"""Multi-head attention implementation using Flax NNX."""

import jax
import jax.numpy as jnp
from flax import nnx
import math
from typing import Optional, Tuple, Any, Dict
import chex

from jax_inference_engine.core.config import ModelConfig


class RotaryPositionalEmbedding:
    """Rotary Position Embedding (RoPE) implementation."""

    def __init__(self, dim: int, max_position_embeddings: int = 2048, base: float = 10000.0):
        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base

        # Precompute frequency tensor
        inv_freq = 1.0 / (base ** (jnp.arange(0, dim, 2).astype(jnp.float32) / dim))
        self.inv_freq = inv_freq

    def __call__(self, seq_len: int, offset: int = 0) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """Generate cos and sin embeddings for given sequence length."""
        t = jnp.arange(seq_len, dtype=jnp.float32) + offset
        freqs = jnp.outer(t, self.inv_freq)
        emb = jnp.concatenate([freqs, freqs], axis=-1)
        return jnp.cos(emb), jnp.sin(emb)


def apply_rotary_pos_emb(
    q: jnp.ndarray,
    k: jnp.ndarray,
    cos: jnp.ndarray,
    sin: jnp.ndarray
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Apply rotary position embedding to query and key tensors."""

    def rotate_half(x):
        """Rotates half the hidden dims of the input."""
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return jnp.concatenate([-x2, x1], axis=-1)

    # Apply rotation
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)

    return q_embed, k_embed


class MultiHeadAttention(nnx.Module):
    """Multi-Head Attention with support for GQA and optional optimizations."""

    def __init__(
        self,
        config: ModelConfig,
        *,
        rngs: nnx.Rngs,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
        precision: Any = None,
    ):
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.precision = precision

        self.hidden_size = config.hidden_size
        self.num_heads = config.num_heads
        self.num_key_value_heads = config.num_key_value_heads or config.num_heads
        self.head_dim = self.hidden_size // self.num_heads

        # Validate dimensions
        assert self.hidden_size % self.num_heads == 0, "hidden_size must be divisible by num_heads"
        assert self.num_heads % self.num_key_value_heads == 0, "num_heads must be divisible by num_key_value_heads"

        self.num_queries_per_kv = self.num_heads // self.num_key_value_heads
        self.is_gqa = self.num_key_value_heads != self.num_heads

        # Linear projections
        self.q_proj = nnx.Linear(
            self.hidden_size,
            self.num_heads * self.head_dim,
            use_bias=config.use_bias,
            dtype=param_dtype,
            rngs=rngs,
        )
        self.k_proj = nnx.Linear(
            self.hidden_size,
            self.num_key_value_heads * self.head_dim,
            use_bias=config.use_bias,
            dtype=param_dtype,
            rngs=rngs,
        )
        self.v_proj = nnx.Linear(
            self.hidden_size,
            self.num_key_value_heads * self.head_dim,
            use_bias=config.use_bias,
            dtype=param_dtype,
            rngs=rngs,
        )
        self.o_proj = nnx.Linear(
            self.num_heads * self.head_dim,
            self.hidden_size,
            use_bias=config.use_bias,
            dtype=param_dtype,
            rngs=rngs,
        )

        # Dropout
        self.dropout = nnx.Dropout(config.attention_dropout, rngs=rngs)

        # Position embeddings
        if config.position_embedding_type == "rope":
            self.rotary_emb = RotaryPositionalEmbedding(
                self.head_dim,
                config.max_position_embeddings,
                config.rope_base,
            )
        else:
            self.rotary_emb = None

        # Attention scaling
        self.scale = 1.0 / math.sqrt(self.head_dim)

    def __call__(
        self,
        hidden_states: jnp.ndarray,
        attention_mask: Optional[jnp.ndarray] = None,
        position_ids: Optional[jnp.ndarray] = None,
        kv_cache: Optional[Dict[str, jnp.ndarray]] = None,
        use_cache: bool = False,
        output_attentions: bool = False,
        deterministic: bool = True,
    ) -> Tuple[jnp.ndarray, Optional[Dict[str, jnp.ndarray]], Optional[jnp.ndarray]]:
        """Forward pass of multi-head attention."""

        batch_size, seq_len, _ = hidden_states.shape

        # Linear projections
        query = self.q_proj(hidden_states)  # (batch, seq_len, num_heads * head_dim)
        key = self.k_proj(hidden_states)    # (batch, seq_len, num_kv_heads * head_dim)
        value = self.v_proj(hidden_states)  # (batch, seq_len, num_kv_heads * head_dim)

        # Reshape to separate heads
        query = query.reshape(batch_size, seq_len, self.num_heads, self.head_dim)
        key = key.reshape(batch_size, seq_len, self.num_key_value_heads, self.head_dim)
        value = value.reshape(batch_size, seq_len, self.num_key_value_heads, self.head_dim)

        # Apply rotary position embeddings if enabled
        if self.rotary_emb is not None:
            kv_seq_len = key.shape[1]
            offset = 0

            if kv_cache is not None and "key" in kv_cache:
                offset = kv_cache["key"].shape[1]
                kv_seq_len += offset

            cos, sin = self.rotary_emb(seq_len, offset)
            query, key = apply_rotary_pos_emb(query, key, cos, sin)

        # Handle KV cache
        if kv_cache is not None:
            if "key" in kv_cache and "value" in kv_cache:
                # Concatenate with cached keys and values
                key = jnp.concatenate([kv_cache["key"], key], axis=1)
                value = jnp.concatenate([kv_cache["value"], value], axis=1)

        # Update cache for next iteration
        updated_cache = None
        if use_cache:
            updated_cache = {"key": key, "value": value}

        # Repeat key-value heads for GQA
        if self.is_gqa:
            key = jnp.repeat(key, self.num_queries_per_kv, axis=2)
            value = jnp.repeat(value, self.num_queries_per_kv, axis=2)

        # Transpose for attention computation
        # From (batch, seq_len, num_heads, head_dim) to (batch, num_heads, seq_len, head_dim)
        query = jnp.transpose(query, (0, 2, 1, 3))
        key = jnp.transpose(key, (0, 2, 1, 3))
        value = jnp.transpose(value, (0, 2, 1, 3))

        # Compute attention scores
        attention_scores = jnp.matmul(query, jnp.transpose(key, (0, 1, 3, 2)))
        attention_scores = attention_scores * self.scale

        # Apply attention mask if provided
        if attention_mask is not None:
            # Ensure mask has the right shape: (batch, 1, seq_len, kv_seq_len)
            if attention_mask.ndim == 2:  # (batch, seq_len)
                attention_mask = attention_mask[:, None, None, :]
            elif attention_mask.ndim == 3:  # (batch, seq_len, kv_seq_len)
                attention_mask = attention_mask[:, None, :, :]

            # Apply mask (assume -inf for masked positions)
            attention_scores = jnp.where(
                attention_mask,
                attention_scores,
                jnp.full_like(attention_scores, -1e9)
            )

        # Apply causal mask for autoregressive generation
        seq_len_q, seq_len_k = attention_scores.shape[-2], attention_scores.shape[-1]
        causal_mask = jnp.tril(jnp.ones((seq_len_q, seq_len_k), dtype=bool))
        attention_scores = jnp.where(
            causal_mask,
            attention_scores,
            jnp.full_like(attention_scores, -1e9)
        )

        # Apply softmax
        attention_probs = jax.nn.softmax(attention_scores, axis=-1)
        attention_probs = attention_probs.astype(self.dtype)

        # Apply dropout
        attention_probs = self.dropout(attention_probs, deterministic=deterministic)

        # Apply attention to values
        attention_output = jnp.matmul(attention_probs, value)

        # Transpose back and reshape
        attention_output = jnp.transpose(attention_output, (0, 2, 1, 3))
        attention_output = attention_output.reshape(batch_size, seq_len, self.hidden_size)

        # Output projection
        attention_output = self.o_proj(attention_output)

        outputs = (attention_output, updated_cache)
        if output_attentions:
            outputs = outputs + (attention_probs,)

        return outputs


def create_causal_mask(seq_len: int, dtype: jnp.dtype = jnp.bool_) -> jnp.ndarray:
    """Create a causal attention mask."""
    return jnp.tril(jnp.ones((seq_len, seq_len), dtype=dtype))


def create_padding_mask(
    input_ids: jnp.ndarray,
    pad_token_id: int,
    dtype: jnp.dtype = jnp.bool_
) -> jnp.ndarray:
    """Create a padding mask from input_ids."""
    return input_ids != pad_token_id


def combine_masks(
    causal_mask: jnp.ndarray,
    padding_mask: Optional[jnp.ndarray] = None
) -> jnp.ndarray:
    """Combine causal and padding masks."""
    if padding_mask is None:
        return causal_mask

    # Expand padding mask to match attention dimensions
    # padding_mask: (batch, seq_len) -> (batch, 1, seq_len, seq_len)
    padding_mask = padding_mask[:, None, None, :]
    padding_mask = jnp.broadcast_to(
        padding_mask,
        (*padding_mask.shape[:-1], causal_mask.shape[-1])
    )

    return causal_mask & padding_mask