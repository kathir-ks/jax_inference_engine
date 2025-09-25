"""Checkpoint loading and conversion utilities."""

import jax
import jax.numpy as jnp
from flax import nnx
import numpy as np
from typing import Dict, Any, Optional, Union, Tuple
from pathlib import Path
import json
import re

from jax_inference_engine.core.config import ModelConfig
from jax_inference_engine.core.models import get_model_class


class CheckpointLoader:
    """Utility class for loading and converting model checkpoints."""

    def __init__(self, config: ModelConfig):
        self.config = config

    def load_from_huggingface(
        self,
        model_path: Union[str, Path],
        rngs: nnx.Rngs,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
    ) -> Any:
        """Load model from HuggingFace checkpoint format."""
        try:
            from transformers import AutoConfig, AutoModelForCausalLM
            import torch
        except ImportError:
            raise ImportError("transformers and torch are required to load HuggingFace checkpoints")

        model_path = Path(model_path)

        # Load HuggingFace config
        hf_config = AutoConfig.from_pretrained(model_path)

        # Create our model config from HuggingFace config
        model_config = self._convert_hf_config(hf_config)

        # Create model
        model_class = get_model_class(model_config.architecture)
        jax_model = model_class(model_config, rngs=rngs, dtype=dtype, param_dtype=param_dtype)

        # Load PyTorch weights
        torch_model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map="cpu",
            trust_remote_code=True,
        )

        # Convert PyTorch state dict to JAX
        jax_params = self._convert_pytorch_to_jax(
            torch_model.state_dict(),
            jax_model,
            model_config
        )

        # Update model parameters
        state = nnx.state(jax_model)
        for key, value in jax_params.items():
            self._set_nested_attr(state, key, value)

        nnx.update(jax_model, state)

        return jax_model

    def load_from_orbax(
        self,
        checkpoint_path: Union[str, Path],
        rngs: nnx.Rngs,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.bfloat16,
    ) -> Any:
        """Load model from Orbax checkpoint format."""
        try:
            import orbax.checkpoint as ocp
        except ImportError:
            raise ImportError("orbax is required to load Orbax checkpoints")

        checkpoint_path = Path(checkpoint_path)

        # Load config
        config_path = checkpoint_path / "config.json"
        if config_path.exists():
            with open(config_path) as f:
                config_dict = json.load(f)
            model_config = ModelConfig.from_dict(config_dict)
        else:
            model_config = self.config

        # Create model
        model_class = get_model_class(model_config.architecture)
        jax_model = model_class(model_config, rngs=rngs, dtype=dtype, param_dtype=param_dtype)

        # Load checkpoint
        checkpointer = ocp.StandardCheckpointer()
        restored_state = checkpointer.restore(checkpoint_path)

        # Update model
        nnx.update(jax_model, restored_state)

        return jax_model

    def _convert_hf_config(self, hf_config: Any) -> ModelConfig:
        """Convert HuggingFace config to our ModelConfig."""

        # Detect architecture
        model_type = getattr(hf_config, 'model_type', 'gpt').lower()

        if model_type in ['gpt', 'gpt2', 'gpt_neox']:
            architecture = 'gpt'
        elif model_type in ['llama', 'code_llama']:
            architecture = 'llama'
        elif model_type in ['qwen', 'qwen2']:
            architecture = 'qwen'
        else:
            # Default to GPT for unknown types
            architecture = 'gpt'

        # Extract common configuration
        config_dict = {
            'name': getattr(hf_config, '_name_or_path', model_type),
            'architecture': architecture,
            'vocab_size': getattr(hf_config, 'vocab_size', 50257),
            'hidden_size': getattr(hf_config, 'hidden_size', None) or getattr(hf_config, 'n_embd', 768),
            'num_layers': getattr(hf_config, 'num_hidden_layers', None) or getattr(hf_config, 'n_layer', 12),
            'num_heads': getattr(hf_config, 'num_attention_heads', None) or getattr(hf_config, 'n_head', 12),
            'max_position_embeddings': getattr(hf_config, 'max_position_embeddings', None) or getattr(hf_config, 'n_positions', 1024),
            'layer_norm_eps': getattr(hf_config, 'layer_norm_epsilon', None) or getattr(hf_config, 'rms_norm_eps', 1e-5),
        }

        # Architecture-specific configurations
        if architecture == 'llama':
            config_dict.update({
                'num_key_value_heads': getattr(hf_config, 'num_key_value_heads', config_dict['num_heads']),
                'intermediate_size': getattr(hf_config, 'intermediate_size', 4 * config_dict['hidden_size']),
                'use_bias': False,
                'position_embedding_type': 'rope',
                'rope_base': getattr(hf_config, 'rope_theta', 10000.0),
            })
        elif architecture == 'qwen':
            config_dict.update({
                'num_key_value_heads': getattr(hf_config, 'num_key_value_heads', config_dict['num_heads']),
                'intermediate_size': getattr(hf_config, 'intermediate_size', 4 * config_dict['hidden_size']),
                'use_bias': False,
                'position_embedding_type': 'rope',
                'rope_base': getattr(hf_config, 'rope_theta', 1000000.0),
            })
        else:  # GPT
            config_dict.update({
                'num_key_value_heads': config_dict['num_heads'],
                'intermediate_size': getattr(hf_config, 'n_inner', 4 * config_dict['hidden_size']),
                'use_bias': True,
                'position_embedding_type': 'learned',
            })

        # Token IDs
        config_dict.update({
            'bos_token_id': getattr(hf_config, 'bos_token_id', 1),
            'eos_token_id': getattr(hf_config, 'eos_token_id', 2),
            'pad_token_id': getattr(hf_config, 'pad_token_id', None),
        })

        return ModelConfig(**config_dict)

    def _convert_pytorch_to_jax(
        self,
        pytorch_state_dict: Dict[str, Any],
        jax_model: Any,
        config: ModelConfig
    ) -> Dict[str, jnp.ndarray]:
        """Convert PyTorch state dict to JAX format."""

        jax_params = {}

        for name, param in pytorch_state_dict.items():
            # Convert to numpy first
            if hasattr(param, 'detach'):
                param = param.detach().cpu().numpy()

            # Convert parameter name from PyTorch to JAX format
            jax_name = self._convert_param_name(name, config)

            if jax_name is None:
                continue

            # Convert parameter value
            jax_param = self._convert_param_value(param, name, config)

            if jax_param is not None:
                jax_params[jax_name] = jax_param

        return jax_params

    def _convert_param_name(self, pytorch_name: str, config: ModelConfig) -> Optional[str]:
        """Convert PyTorch parameter name to JAX format."""

        # Remove common prefixes
        name = pytorch_name
        for prefix in ['model.', 'transformer.', 'gpt_neox.']:
            if name.startswith(prefix):
                name = name[len(prefix):]
                break

        # Handle different architectures
        if config.architecture == 'gpt':
            return self._convert_gpt_param_name(name)
        elif config.architecture == 'llama':
            return self._convert_llama_param_name(name)
        elif config.architecture == 'qwen':
            return self._convert_qwen_param_name(name)

        return None

    def _convert_gpt_param_name(self, name: str) -> Optional[str]:
        """Convert GPT parameter names."""

        # Token embeddings
        if name == 'wte.weight':
            return 'transformer.embed_tokens.embedding'

        # Position embeddings
        if name == 'wpe.weight':
            return 'transformer.embed_positions.embedding'

        # Layer norm
        if name == 'ln_f.weight':
            return 'transformer.norm.scale'
        if name == 'ln_f.bias':
            return 'transformer.norm.bias'

        # Transformer layers
        layer_match = re.match(r'h\.(\d+)\.(.*)', name)
        if layer_match:
            layer_idx = layer_match.group(1)
            param_name = layer_match.group(2)

            base_path = f'transformer.layers.{layer_idx}'

            # Attention
            if param_name == 'attn.c_attn.weight':
                return f'{base_path}.self_attn.qkv_proj.kernel'
            elif param_name == 'attn.c_attn.bias':
                return f'{base_path}.self_attn.qkv_proj.bias'
            elif param_name == 'attn.c_proj.weight':
                return f'{base_path}.self_attn.o_proj.kernel'
            elif param_name == 'attn.c_proj.bias':
                return f'{base_path}.self_attn.o_proj.bias'

            # MLP
            elif param_name == 'mlp.c_fc.weight':
                return f'{base_path}.mlp.gate_proj.kernel'
            elif param_name == 'mlp.c_fc.bias':
                return f'{base_path}.mlp.gate_proj.bias'
            elif param_name == 'mlp.c_proj.weight':
                return f'{base_path}.mlp.down_proj.kernel'
            elif param_name == 'mlp.c_proj.bias':
                return f'{base_path}.mlp.down_proj.bias'

            # Layer norms
            elif param_name == 'ln_1.weight':
                return f'{base_path}.ln_1.scale'
            elif param_name == 'ln_1.bias':
                return f'{base_path}.ln_1.bias'
            elif param_name == 'ln_2.weight':
                return f'{base_path}.ln_2.scale'
            elif param_name == 'ln_2.bias':
                return f'{base_path}.ln_2.bias'

        # LM head
        if name == 'lm_head.weight':
            return 'lm_head.kernel'

        return None

    def _convert_llama_param_name(self, name: str) -> Optional[str]:
        """Convert LLaMA parameter names."""

        # Token embeddings
        if name == 'embed_tokens.weight':
            return 'transformer.embed_tokens.embedding'

        # Layer norm
        if name == 'norm.weight':
            return 'transformer.norm.weight'

        # Transformer layers
        layer_match = re.match(r'layers\.(\d+)\.(.*)', name)
        if layer_match:
            layer_idx = layer_match.group(1)
            param_name = layer_match.group(2)

            base_path = f'transformer.layers.{layer_idx}'

            # Attention
            if param_name == 'self_attn.q_proj.weight':
                return f'{base_path}.self_attn.q_proj.kernel'
            elif param_name == 'self_attn.k_proj.weight':
                return f'{base_path}.self_attn.k_proj.kernel'
            elif param_name == 'self_attn.v_proj.weight':
                return f'{base_path}.self_attn.v_proj.kernel'
            elif param_name == 'self_attn.o_proj.weight':
                return f'{base_path}.self_attn.o_proj.kernel'

            # MLP
            elif param_name == 'mlp.gate_proj.weight':
                return f'{base_path}.mlp.gate_proj.kernel'
            elif param_name == 'mlp.up_proj.weight':
                return f'{base_path}.mlp.up_proj.kernel'
            elif param_name == 'mlp.down_proj.weight':
                return f'{base_path}.mlp.down_proj.kernel'

            # Layer norms
            elif param_name == 'input_layernorm.weight':
                return f'{base_path}.input_layernorm.weight'
            elif param_name == 'post_attention_layernorm.weight':
                return f'{base_path}.post_attention_layernorm.weight'

        # LM head
        if name == 'lm_head.weight':
            return 'lm_head.kernel'

        return None

    def _convert_qwen_param_name(self, name: str) -> Optional[str]:
        """Convert Qwen parameter names."""
        # Qwen uses similar structure to LLaMA
        return self._convert_llama_param_name(name)

    def _convert_param_value(
        self,
        param: np.ndarray,
        name: str,
        config: ModelConfig
    ) -> Optional[jnp.ndarray]:
        """Convert parameter value from PyTorch to JAX format."""

        # Convert to JAX array
        jax_param = jnp.array(param)

        # Handle weight matrix transposition (PyTorch uses (out_features, in_features), JAX uses (in_features, out_features))
        if 'weight' in name and jax_param.ndim == 2:
            jax_param = jax_param.T

        # Handle combined QKV projections for GPT models
        if 'c_attn.weight' in name and config.architecture == 'gpt':
            # Split combined QKV weight into separate Q, K, V
            hidden_size = config.hidden_size
            q_weight = jax_param[:, :hidden_size]
            k_weight = jax_param[:, hidden_size:2*hidden_size]
            v_weight = jax_param[:, 2*hidden_size:]

            # Return as combined for now - will be handled in model loading
            return jax_param

        return jax_param

    def _set_nested_attr(self, obj: Any, attr_path: str, value: Any) -> None:
        """Set nested attribute using dot notation."""
        parts = attr_path.split('.')
        current = obj

        for part in parts[:-1]:
            if hasattr(current, part):
                current = getattr(current, part)
            else:
                return  # Skip if path doesn't exist

        if hasattr(current, parts[-1]):
            setattr(current, parts[-1], value)


def load_model_from_checkpoint(
    checkpoint_path: Union[str, Path],
    config: Optional[ModelConfig] = None,
    checkpoint_format: str = "auto",
    rngs: Optional[nnx.Rngs] = None,
    dtype: jnp.dtype = jnp.bfloat16,
    param_dtype: jnp.dtype = jnp.bfloat16,
) -> Any:
    """Load model from various checkpoint formats.

    Args:
        checkpoint_path: Path to the checkpoint
        config: Model configuration (will be inferred if None)
        checkpoint_format: Format of checkpoint ("auto", "huggingface", "orbax")
        rngs: Random number generators
        dtype: Model dtype
        param_dtype: Parameter dtype

    Returns:
        Loaded JAX model
    """

    if rngs is None:
        rngs = nnx.Rngs(0)

    checkpoint_path = Path(checkpoint_path)

    # Auto-detect format
    if checkpoint_format == "auto":
        if (checkpoint_path / "config.json").exists() and (checkpoint_path / "pytorch_model.bin").exists():
            checkpoint_format = "huggingface"
        elif checkpoint_path.is_dir() and any(checkpoint_path.glob("checkpoint_*")):
            checkpoint_format = "orbax"
        else:
            raise ValueError(f"Cannot auto-detect checkpoint format for {checkpoint_path}")

    # Use default config if none provided
    if config is None:
        config = ModelConfig()

    loader = CheckpointLoader(config)

    if checkpoint_format == "huggingface":
        return loader.load_from_huggingface(checkpoint_path, rngs, dtype, param_dtype)
    elif checkpoint_format == "orbax":
        return loader.load_from_orbax(checkpoint_path, rngs, dtype, param_dtype)
    else:
        raise ValueError(f"Unknown checkpoint format: {checkpoint_format}")