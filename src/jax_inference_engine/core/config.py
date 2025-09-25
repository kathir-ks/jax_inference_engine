"""Configuration classes for the inference engine."""

from dataclasses import dataclass
from typing import Optional, Literal, Dict, Any
from pathlib import Path


@dataclass
class ModelConfig:
    """Configuration for model architecture and loading."""

    # Model identification
    name: str = "gpt2"
    path: Optional[str] = None
    architecture: str = "gpt"  # gpt, llama, qwen

    # Model architecture parameters
    vocab_size: int = 50257
    hidden_size: int = 768
    num_layers: int = 12
    num_heads: int = 12
    num_key_value_heads: Optional[int] = None  # For GQA, defaults to num_heads
    intermediate_size: Optional[int] = None  # For MLP, defaults to 4 * hidden_size
    max_position_embeddings: int = 1024

    # Attention configuration
    attention_dropout: float = 0.0
    hidden_dropout: float = 0.0
    layer_norm_eps: float = 1e-5
    use_bias: bool = True

    # Position embeddings
    position_embedding_type: str = "learned"  # learned, rope, alibi
    rope_base: float = 10000.0
    rope_scaling: Optional[Dict[str, Any]] = None

    # Data types and precision
    dtype: str = "bfloat16"  # float32, bfloat16, float16
    param_dtype: str = "bfloat16"

    # Special tokens
    bos_token_id: int = 1
    eos_token_id: int = 2
    pad_token_id: Optional[int] = None


@dataclass
class ServingConfig:
    """Configuration for serving and API."""

    # Server settings
    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 1

    # Request handling
    max_concurrent_requests: int = 256
    request_timeout: float = 300.0
    max_queue_size: int = 1000

    # Generation defaults
    default_max_tokens: int = 256
    default_temperature: float = 0.8
    default_top_p: float = 0.9
    default_top_k: int = 40

    # Safety and limits
    max_prompt_length: int = 2048
    max_generation_length: int = 2048
    rate_limit_rpm: Optional[int] = None
    enable_streaming: bool = True


@dataclass
class OptimizationConfig:
    """Configuration for performance optimizations."""

    # Memory management
    enable_kv_cache: bool = True
    kv_cache_dtype: str = "bfloat16"
    max_kv_cache_size_gb: float = 32.0

    # Batching
    max_batch_size: int = 32
    enable_dynamic_batching: bool = True
    batching_strategy: str = "continuous"  # continuous, static
    padding_strategy: str = "left"  # left, right

    # Quantization
    enable_weight_quantization: bool = False
    weight_quantization_bits: int = 8
    enable_kv_quantization: bool = False
    kv_quantization_bits: int = 8

    # Compilation and JIT
    enable_jit: bool = True
    enable_xla: bool = True
    compilation_cache: bool = True

    # Memory optimization
    enable_gradient_checkpointing: bool = False
    enable_activation_checkpointing: bool = False
    memory_efficient_attention: bool = True


@dataclass
class HardwareConfig:
    """Configuration for hardware and parallelization."""

    # Device settings
    device_type: Literal["cpu", "gpu", "tpu"] = "cpu"
    num_devices: int = 1
    device_memory_gb: Optional[float] = None

    # Parallelization
    model_parallel_size: int = 1
    data_parallel_size: int = 1
    pipeline_parallel_size: int = 1

    # TPU specific
    tpu_topology: Optional[str] = None
    use_bfloat16: bool = True

    # GPU specific
    gpu_memory_fraction: float = 0.9
    enable_mixed_precision: bool = True


@dataclass
class EngineConfig:
    """Main configuration class combining all sub-configurations."""

    model: ModelConfig
    serving: ServingConfig
    optimization: OptimizationConfig
    hardware: HardwareConfig

    # Logging and monitoring
    log_level: str = "INFO"
    enable_metrics: bool = True
    metrics_port: int = 8001

    # Checkpointing and persistence
    checkpoint_dir: Optional[str] = None
    save_checkpoints: bool = False
    checkpoint_interval: int = 1000

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "EngineConfig":
        """Create config from dictionary."""
        return cls(
            model=ModelConfig(**config_dict.get("model", {})),
            serving=ServingConfig(**config_dict.get("serving", {})),
            optimization=OptimizationConfig(**config_dict.get("optimization", {})),
            hardware=HardwareConfig(**config_dict.get("hardware", {})),
            **{k: v for k, v in config_dict.items()
               if k not in ["model", "serving", "optimization", "hardware"]}
        )

    @classmethod
    def from_file(cls, config_path: str) -> "EngineConfig":
        """Load configuration from YAML file."""
        import yaml

        with open(config_path, 'r') as f:
            config_dict = yaml.safe_load(f)

        return cls.from_dict(config_dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        from dataclasses import asdict
        return asdict(self)

    def save(self, config_path: str) -> None:
        """Save configuration to YAML file."""
        import yaml

        config_dict = self.to_dict()
        Path(config_path).parent.mkdir(parents=True, exist_ok=True)

        with open(config_path, 'w') as f:
            yaml.dump(config_dict, f, default_flow_style=False, indent=2)


def get_default_config(model_name: str = "gpt2") -> EngineConfig:
    """Get default configuration for common models."""

    configs = {
        "gpt2": EngineConfig(
            model=ModelConfig(
                name="gpt2",
                architecture="gpt",
                vocab_size=50257,
                hidden_size=768,
                num_layers=12,
                num_heads=12,
                max_position_embeddings=1024,
            ),
            serving=ServingConfig(),
            optimization=OptimizationConfig(),
            hardware=HardwareConfig(),
        ),
        "llama-7b": EngineConfig(
            model=ModelConfig(
                name="llama-7b",
                architecture="llama",
                vocab_size=32000,
                hidden_size=4096,
                num_layers=32,
                num_heads=32,
                num_key_value_heads=32,
                intermediate_size=11008,
                max_position_embeddings=2048,
                position_embedding_type="rope",
            ),
            serving=ServingConfig(
                max_prompt_length=2048,
                max_generation_length=2048,
            ),
            optimization=OptimizationConfig(
                max_batch_size=16,
                enable_kv_cache=True,
            ),
            hardware=HardwareConfig(
                device_type="gpu",
                use_bfloat16=True,
            ),
        ),
        "qwen-7b": EngineConfig(
            model=ModelConfig(
                name="qwen-7b",
                architecture="qwen",
                vocab_size=151936,
                hidden_size=4096,
                num_layers=32,
                num_heads=32,
                num_key_value_heads=32,
                intermediate_size=22016,
                max_position_embeddings=8192,
                position_embedding_type="rope",
                rope_base=1000000.0,
            ),
            serving=ServingConfig(
                max_prompt_length=8192,
                max_generation_length=2048,
            ),
            optimization=OptimizationConfig(
                max_batch_size=8,
                enable_kv_cache=True,
            ),
            hardware=HardwareConfig(
                device_type="tpu",
                use_bfloat16=True,
            ),
        ),
    }

    return configs.get(model_name, configs["gpt2"])