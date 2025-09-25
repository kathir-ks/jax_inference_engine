"""Transformer block and MLP implementations using Flax NNX."""

import jax
import jax.numpy as jnp
from flax import nnx
from typing import Optional, Tuple, Dict, Any
import chex

from jax_inference_engine.core.config import ModelConfig
from jax_inference_engine.core.attention import MultiHeadAttention


class MLP(nnx.Module):
    """Multi-Layer Perceptron (Feed-Forward Network) implementation."""

    def __init__(
        self,
        config: ModelConfig,
        *,
        rngs: nnx.Rngs,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
    ):
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype

        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size or (4 * config.hidden_size)

        # Linear layers
        self.gate_proj = nnx.Linear(
            self.hidden_size,
            self.intermediate_size,
            use_bias=config.use_bias,
            dtype=param_dtype,
            rngs=rngs,
        )

        # For architectures that use gated FFN (like LLaMA)
        if config.architecture in ["llama", "qwen"]:
            self.up_proj = nnx.Linear(
                self.hidden_size,
                self.intermediate_size,
                use_bias=config.use_bias,
                dtype=param_dtype,
                rngs=rngs,
            )
            self.use_gated_ffn = True
        else:
            self.use_gated_ffn = False

        self.down_proj = nnx.Linear(
            self.intermediate_size,
            self.hidden_size,
            use_bias=config.use_bias,
            dtype=param_dtype,
            rngs=rngs,
        )

        # Dropout
        self.dropout = nnx.Dropout(config.hidden_dropout, rngs=rngs)

    def __call__(
        self,
        hidden_states: jnp.ndarray,
        deterministic: bool = True,
    ) -> jnp.ndarray:
        """Forward pass of MLP."""

        if self.use_gated_ffn:
            # Gated FFN as used in LLaMA/Qwen: SiLU(gate(x)) * up(x)
            gate_output = self.gate_proj(hidden_states)
            gate_output = jax.nn.silu(gate_output)

            up_output = self.up_proj(hidden_states)
            hidden_states = gate_output * up_output
        else:
            # Standard FFN as used in GPT: GELU(gate(x))
            hidden_states = self.gate_proj(hidden_states)
            hidden_states = jax.nn.gelu(hidden_states)

        # Output projection
        hidden_states = self.down_proj(hidden_states)
        hidden_states = self.dropout(hidden_states, deterministic=deterministic)

        return hidden_states


class RMSNorm(nnx.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        *,
        rngs: nnx.Rngs,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
    ):
        self.eps = eps
        self.dtype = dtype
        self.param_dtype = param_dtype

        # Learnable scale parameter
        self.weight = nnx.Param(
            jnp.ones(hidden_size, dtype=param_dtype)
        )

    def __call__(self, hidden_states: jnp.ndarray) -> jnp.ndarray:
        """Apply RMS normalization."""
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.astype(jnp.float32)

        # Compute RMS
        variance = jnp.mean(jnp.square(hidden_states), axis=-1, keepdims=True)
        hidden_states = hidden_states * jax.lax.rsqrt(variance + self.eps)

        # Apply scale and convert back to original dtype
        hidden_states = self.weight * hidden_states
        return hidden_states.astype(input_dtype)


class TransformerBlock(nnx.Module):
    """Single Transformer block with attention and MLP."""

    def __init__(
        self,
        config: ModelConfig,
        layer_idx: int,
        *,
        rngs: nnx.Rngs,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
    ):
        self.config = config
        self.layer_idx = layer_idx
        self.dtype = dtype
        self.param_dtype = param_dtype

        # Self-attention
        self.self_attn = MultiHeadAttention(
            config,
            rngs=rngs,
            dtype=dtype,
            param_dtype=param_dtype,
        )

        # MLP
        self.mlp = MLP(
            config,
            rngs=rngs,
            dtype=dtype,
            param_dtype=param_dtype,
        )

        # Layer normalization
        if config.architecture in ["llama", "qwen"]:
            # Pre-normalization with RMSNorm
            self.input_layernorm = RMSNorm(
                config.hidden_size,
                config.layer_norm_eps,
                rngs=rngs,
                dtype=dtype,
                param_dtype=param_dtype,
            )
            self.post_attention_layernorm = RMSNorm(
                config.hidden_size,
                config.layer_norm_eps,
                rngs=rngs,
                dtype=dtype,
                param_dtype=param_dtype,
            )
            self.use_rms_norm = True
        else:
            # Standard LayerNorm as used in GPT
            self.ln_1 = nnx.LayerNorm(
                config.hidden_size,
                epsilon=config.layer_norm_eps,
                use_bias=config.use_bias,
                rngs=rngs,
                dtype=dtype,
                param_dtype=param_dtype,
            )
            self.ln_2 = nnx.LayerNorm(
                config.hidden_size,
                epsilon=config.layer_norm_eps,
                use_bias=config.use_bias,
                rngs=rngs,
                dtype=dtype,
                param_dtype=param_dtype,
            )
            self.use_rms_norm = False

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
        """Forward pass of transformer block."""

        residual = hidden_states

        # Pre-normalization
        if self.use_rms_norm:
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states = self.ln_1(hidden_states)

        # Self-attention
        attn_outputs = self.self_attn(
            hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            kv_cache=kv_cache,
            use_cache=use_cache,
            output_attentions=output_attentions,
            deterministic=deterministic,
        )

        attn_output = attn_outputs[0]
        updated_cache = attn_outputs[1] if len(attn_outputs) > 1 else None
        attn_weights = attn_outputs[2] if len(attn_outputs) > 2 else None

        # Residual connection
        hidden_states = residual + attn_output
        residual = hidden_states

        # Post-attention normalization
        if self.use_rms_norm:
            hidden_states = self.post_attention_layernorm(hidden_states)
        else:
            hidden_states = self.ln_2(hidden_states)

        # MLP
        mlp_output = self.mlp(hidden_states, deterministic=deterministic)

        # Residual connection
        hidden_states = residual + mlp_output

        outputs = (hidden_states, updated_cache)
        if output_attentions:
            outputs = outputs + (attn_weights,)

        return outputs


class TransformerModel(nnx.Module):
    """Complete Transformer model with embedding and multiple blocks."""

    def __init__(
        self,
        config: ModelConfig,
        *,
        rngs: nnx.Rngs,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
    ):
        self.config = config
        self.dtype = dtype
        self.param_dtype = param_dtype

        # Token embeddings
        self.embed_tokens = nnx.Embed(
            config.vocab_size,
            config.hidden_size,
            dtype=param_dtype,
            rngs=rngs,
        )

        # Position embeddings (for architectures that use learned positions)
        if config.position_embedding_type == "learned":
            self.embed_positions = nnx.Embed(
                config.max_position_embeddings,
                config.hidden_size,
                dtype=param_dtype,
                rngs=rngs,
            )
        else:
            self.embed_positions = None

        # Embedding dropout
        self.embed_dropout = nnx.Dropout(config.hidden_dropout, rngs=rngs)

        # Transformer blocks
        self.layers = [
            TransformerBlock(
                config,
                layer_idx=i,
                rngs=rngs,
                dtype=dtype,
                param_dtype=param_dtype,
            )
            for i in range(config.num_layers)
        ]

        # Final layer norm
        if config.architecture in ["llama", "qwen"]:
            self.norm = RMSNorm(
                config.hidden_size,
                config.layer_norm_eps,
                rngs=rngs,
                dtype=dtype,
                param_dtype=param_dtype,
            )
        else:
            self.norm = nnx.LayerNorm(
                config.hidden_size,
                epsilon=config.layer_norm_eps,
                use_bias=config.use_bias,
                rngs=rngs,
                dtype=dtype,
                param_dtype=param_dtype,
            )

    def __call__(
        self,
        input_ids: jnp.ndarray,
        attention_mask: Optional[jnp.ndarray] = None,
        position_ids: Optional[jnp.ndarray] = None,
        past_key_values: Optional[Dict[int, Dict[str, jnp.ndarray]]] = None,
        use_cache: bool = False,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
        deterministic: bool = True,
    ) -> Dict[str, Any]:
        """Forward pass of the complete transformer model."""

        batch_size, seq_len = input_ids.shape

        # Generate position IDs if not provided
        if position_ids is None:
            if past_key_values is not None and len(past_key_values) > 0:
                # For generation, start from the length of cached sequences
                past_length = next(iter(past_key_values.values()))["key"].shape[1]
                position_ids = jnp.arange(past_length, past_length + seq_len)[None, :]
                position_ids = jnp.broadcast_to(position_ids, (batch_size, seq_len))
            else:
                position_ids = jnp.arange(seq_len)[None, :]
                position_ids = jnp.broadcast_to(position_ids, (batch_size, seq_len))

        # Token embeddings
        hidden_states = self.embed_tokens(input_ids)

        # Position embeddings (if using learned positions)
        if self.embed_positions is not None:
            position_embeddings = self.embed_positions(position_ids)
            hidden_states = hidden_states + position_embeddings

        # Embedding dropout
        hidden_states = self.embed_dropout(hidden_states, deterministic=deterministic)

        # Initialize outputs
        all_hidden_states = [] if output_hidden_states else None
        all_attentions = [] if output_attentions else None
        next_cache = {} if use_cache else None

        # Pass through transformer blocks
        for layer_idx, layer in enumerate(self.layers):
            if output_hidden_states:
                all_hidden_states.append(hidden_states)

            # Get layer's past key-values
            past_kv = past_key_values.get(layer_idx) if past_key_values else None

            # Forward pass through layer
            layer_outputs = layer(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                kv_cache=past_kv,
                use_cache=use_cache,
                output_attentions=output_attentions,
                deterministic=deterministic,
            )

            hidden_states = layer_outputs[0]

            if use_cache:
                next_cache[layer_idx] = layer_outputs[1]

            if output_attentions:
                all_attentions.append(layer_outputs[-1])

        # Final layer norm
        hidden_states = self.norm(hidden_states)

        if output_hidden_states:
            all_hidden_states.append(hidden_states)

        return {
            "last_hidden_state": hidden_states,
            "past_key_values": next_cache,
            "hidden_states": all_hidden_states,
            "attentions": all_attentions,
        }