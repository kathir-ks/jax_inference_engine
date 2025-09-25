"""Base language model class with common functionality."""

import jax
import jax.numpy as jnp
from flax import nnx
from typing import Optional, Dict, Any, Union, List
import chex
from abc import ABC, abstractmethod

from jax_inference_engine.core.config import ModelConfig
from jax_inference_engine.core.transformer import TransformerModel


class BaseLanguageModel(nnx.Module, ABC):
    """Base class for all language models."""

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

        # Core transformer model
        self.transformer = TransformerModel(
            config,
            rngs=rngs,
            dtype=dtype,
            param_dtype=param_dtype,
        )

        # Language modeling head
        self.lm_head = nnx.Linear(
            config.hidden_size,
            config.vocab_size,
            use_bias=False,  # Most modern models don't use bias in the final layer
            dtype=param_dtype,
            rngs=rngs,
        )

    def __call__(
        self,
        input_ids: jnp.ndarray,
        attention_mask: Optional[jnp.ndarray] = None,
        position_ids: Optional[jnp.ndarray] = None,
        past_key_values: Optional[Dict[int, Dict[str, jnp.ndarray]]] = None,
        labels: Optional[jnp.ndarray] = None,
        use_cache: bool = False,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
        return_dict: bool = True,
        deterministic: bool = True,
    ) -> Dict[str, Any]:
        """Forward pass of the language model."""

        # Get transformer outputs
        transformer_outputs = self.transformer(
            input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            deterministic=deterministic,
        )

        hidden_states = transformer_outputs["last_hidden_state"]

        # Compute logits
        logits = self.lm_head(hidden_states)

        # Compute loss if labels are provided
        loss = None
        if labels is not None:
            # Shift labels for causal language modeling
            shifted_labels = labels[..., 1:]
            shifted_logits = logits[..., :-1, :]

            # Compute cross-entropy loss
            loss = self.compute_loss(shifted_logits, shifted_labels)

        outputs = {
            "logits": logits,
            "loss": loss,
            "past_key_values": transformer_outputs["past_key_values"],
            "hidden_states": transformer_outputs["hidden_states"],
            "attentions": transformer_outputs["attentions"],
        }

        if not return_dict:
            return tuple(v for v in outputs.values() if v is not None)

        return outputs

    def compute_loss(
        self,
        logits: jnp.ndarray,
        labels: jnp.ndarray,
        ignore_index: int = -100
    ) -> jnp.ndarray:
        """Compute cross-entropy loss for language modeling."""

        # Create mask for valid tokens (not ignore_index)
        valid_mask = labels != ignore_index

        # Reshape for loss computation
        flat_logits = logits.reshape(-1, logits.shape[-1])
        flat_labels = labels.reshape(-1)
        flat_mask = valid_mask.reshape(-1)

        # Compute cross-entropy loss
        log_probs = jax.nn.log_softmax(flat_logits, axis=-1)
        token_losses = -jnp.take_along_axis(
            log_probs,
            flat_labels[..., None],
            axis=-1
        ).squeeze(-1)

        # Apply mask and compute mean
        masked_losses = token_losses * flat_mask
        loss = jnp.sum(masked_losses) / jnp.sum(flat_mask)

        return loss

    def prepare_inputs_for_generation(
        self,
        input_ids: jnp.ndarray,
        past_key_values: Optional[Dict[int, Dict[str, jnp.ndarray]]] = None,
        attention_mask: Optional[jnp.ndarray] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """Prepare inputs for generation."""

        # If we have past key values, only pass the last token
        if past_key_values is not None:
            input_ids = input_ids[:, -1:]

        model_inputs = {
            "input_ids": input_ids,
            "past_key_values": past_key_values,
            "use_cache": True,
        }

        if attention_mask is not None:
            model_inputs["attention_mask"] = attention_mask

        return model_inputs

    def update_inputs_for_generation(
        self,
        model_outputs: Dict[str, Any],
        model_kwargs: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Update model kwargs for next generation step."""

        # Update past key values
        if "past_key_values" in model_outputs:
            model_kwargs["past_key_values"] = model_outputs["past_key_values"]

        # Update attention mask if provided
        if "attention_mask" in model_kwargs and model_kwargs["attention_mask"] is not None:
            attention_mask = model_kwargs["attention_mask"]
            batch_size = attention_mask.shape[0]
            new_mask = jnp.ones((batch_size, 1), dtype=attention_mask.dtype)
            model_kwargs["attention_mask"] = jnp.concatenate([attention_mask, new_mask], axis=1)

        return model_kwargs

    @abstractmethod
    def get_architecture_name(self) -> str:
        """Get the architecture name for this model."""
        pass

    def get_num_params(self, trainable_only: bool = True) -> int:
        """Get the number of parameters in the model."""
        state = nnx.state(self)
        total_params = 0

        def count_params(x):
            if isinstance(x, jnp.ndarray):
                return x.size
            return 0

        total_params = sum(
            jax.tree_util.tree_reduce(
                lambda x, y: x + count_params(y),
                param,
                initializer=0
            )
            for param in jax.tree_util.tree_leaves(state)
        )

        return total_params

    def get_memory_usage(self) -> Dict[str, float]:
        """Estimate memory usage of the model."""
        state = nnx.state(self)
        param_memory = 0
        buffer_memory = 0

        def get_memory(x):
            if isinstance(x, jnp.ndarray):
                # Memory in bytes
                return x.size * x.dtype.itemsize
            return 0

        param_memory = sum(
            jax.tree_util.tree_reduce(
                lambda x, y: x + get_memory(y),
                param,
                initializer=0
            )
            for param in jax.tree_util.tree_leaves(state)
        )

        # Convert to MB
        param_memory_mb = param_memory / (1024 * 1024)

        return {
            "params_mb": param_memory_mb,
            "total_mb": param_memory_mb + buffer_memory,
        }

    def save_checkpoint(self, path: str) -> None:
        """Save model checkpoint."""
        import orbax.checkpoint as ocp

        checkpointer = ocp.StandardCheckpointer()
        state = nnx.state(self)
        checkpointer.save(path, state)