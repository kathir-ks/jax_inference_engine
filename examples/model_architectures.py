"""Examples of different model architectures."""

from jax_inference_engine.core.config import get_default_config
from jax_inference_engine.core.models.gpt import create_gpt2_config, create_gpt2_large_config
from jax_inference_engine.core.models.llama import create_llama_7b_config, create_llama2_70b_config
from jax_inference_engine.core.models.qwen import create_qwen_7b_config, create_qwen25_7b_config


def show_model_configs():
    """Show different model configurations."""

    print("JAX Inference Engine - Supported Model Architectures")
    print("=" * 60)

    # GPT models
    print("\n1. GPT Models:")
    print("-" * 20)

    gpt2_config = create_gpt2_config()
    print(f"GPT-2: {gpt2_config.num_layers}L, {gpt2_config.hidden_size}H, {gpt2_config.num_heads}A")
    print(f"  Vocab size: {gpt2_config.vocab_size:,}")
    print(f"  Max length: {gpt2_config.max_position_embeddings:,}")

    gpt2_large = create_gpt2_large_config()
    print(f"GPT-2 Large: {gpt2_large.num_layers}L, {gpt2_large.hidden_size}H, {gpt2_large.num_heads}A")

    # LLaMA models
    print("\n2. LLaMA Models:")
    print("-" * 20)

    llama_7b = create_llama_7b_config()
    print(f"LLaMA-7B: {llama_7b.num_layers}L, {llama_7b.hidden_size}H, {llama_7b.num_heads}A")
    print(f"  Vocab size: {llama_7b.vocab_size:,}")
    print(f"  Max length: {llama_7b.max_position_embeddings:,}")
    print(f"  Uses RoPE: {llama_7b.position_embedding_type}")

    llama2_70b = create_llama2_70b_config()
    print(f"LLaMA2-70B: {llama2_70b.num_layers}L, {llama2_70b.hidden_size}H")
    print(f"  Query heads: {llama2_70b.num_heads}")
    print(f"  KV heads: {llama2_70b.num_key_value_heads} (GQA)")

    # Qwen models
    print("\n3. Qwen Models:")
    print("-" * 20)

    qwen_7b = create_qwen_7b_config()
    print(f"Qwen-7B: {qwen_7b.num_layers}L, {qwen_7b.hidden_size}H, {qwen_7b.num_heads}A")
    print(f"  Vocab size: {qwen_7b.vocab_size:,}")
    print(f"  Max length: {qwen_7b.max_position_embeddings:,}")
    print(f"  RoPE base: {qwen_7b.rope_base:,}")

    qwen25_7b = create_qwen25_7b_config()
    print(f"Qwen2.5-7B: {qwen25_7b.num_layers}L, {qwen25_7b.hidden_size}H")
    print(f"  Query heads: {qwen25_7b.num_heads}")
    print(f"  KV heads: {qwen25_7b.num_key_value_heads} (GQA)")
    print(f"  Max length: {qwen25_7b.max_position_embeddings:,}")

    print("\n" + "=" * 60)
    print("Key Features:")
    print("• GPT: Learned positional embeddings, full attention")
    print("• LLaMA: RoPE, RMS norm, SiLU activation, no bias")
    print("• Qwen: RoPE with high base, GQA, long context support")


def estimate_memory_usage():
    """Estimate memory usage for different models."""

    print("\nMemory Usage Estimates (bfloat16):")
    print("=" * 40)

    models = [
        ("GPT-2", create_gpt2_config()),
        ("GPT-2 Large", create_gpt2_large_config()),
        ("LLaMA-7B", create_llama_7b_config()),
        ("LLaMA2-70B", create_llama2_70b_config()),
        ("Qwen-7B", create_qwen_7b_config()),
        ("Qwen2.5-7B", create_qwen25_7b_config()),
    ]

    for name, config in models:
        # Rough parameter count estimation
        vocab_params = config.vocab_size * config.hidden_size
        embedding_params = config.max_position_embeddings * config.hidden_size if config.position_embedding_type == "learned" else 0

        # Per layer parameters
        attention_params = config.hidden_size * config.hidden_size * 4  # q, k, v, o projections
        if config.num_key_value_heads != config.num_heads:  # GQA
            kv_size = config.num_key_value_heads * (config.hidden_size // config.num_heads)
            attention_params = config.hidden_size * config.hidden_size * 2 + kv_size * config.hidden_size * 2  # q, k, v, o

        mlp_params = config.hidden_size * config.intermediate_size * 2
        if config.architecture in ["llama", "qwen"]:
            mlp_params = config.hidden_size * config.intermediate_size * 3  # gate, up, down

        layer_norm_params = config.hidden_size * 2 if config.use_bias else config.hidden_size

        total_layer_params = (attention_params + mlp_params + layer_norm_params) * config.num_layers

        total_params = vocab_params + embedding_params + total_layer_params
        memory_gb = (total_params * 2) / (1024**3)  # bfloat16 = 2 bytes per param

        print(f"{name:15}: {total_params/1e9:6.1f}B params, ~{memory_gb:5.1f} GB")


def show_architecture_differences():
    """Show key architectural differences."""

    print("\nArchitectural Differences:")
    print("=" * 30)

    print("\nAttention Mechanisms:")
    print("• GPT: Multi-Head Attention (MHA)")
    print("• LLaMA-7B: Multi-Head Attention")
    print("• LLaMA2-70B: Grouped Query Attention (GQA) - 8 KV heads for 64 Q heads")
    print("• Qwen2.5: Grouped Query Attention - 4 KV heads for 32 Q heads")

    print("\nPosition Embeddings:")
    print("• GPT: Learned absolute positions")
    print("• LLaMA/Qwen: Rotary Position Embedding (RoPE)")
    print("• Qwen: Higher RoPE base (1M vs 10K) for longer sequences")

    print("\nNormalization:")
    print("• GPT: LayerNorm with bias")
    print("• LLaMA/Qwen: RMSNorm without bias")

    print("\nActivations:")
    print("• GPT: GELU in MLP")
    print("• LLaMA/Qwen: SiLU (Swish) in gated MLP")

    print("\nContext Length:")
    print("• GPT-2: 1K tokens")
    print("• LLaMA: 2K tokens")
    print("• LLaMA2: 4K tokens")
    print("• Qwen: 8K tokens")
    print("• Qwen2.5: 131K tokens")


if __name__ == "__main__":
    show_model_configs()
    estimate_memory_usage()
    show_architecture_differences()