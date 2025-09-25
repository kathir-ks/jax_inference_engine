"""Basic usage example for JAX Inference Engine."""

import jax
from jax_inference_engine import InferenceEngine
from jax_inference_engine.core.config import get_default_config


def main():
    """Basic usage example."""

    print("JAX Inference Engine - Basic Usage Example")
    print("=" * 50)

    # Check available devices
    print(f"Available JAX devices: {jax.devices()}")

    # Create a default configuration for GPT-2
    config = get_default_config("gpt2")
    print(f"Using model configuration: {config.model.name}")

    # Create inference engine
    # Note: In a real scenario, you would load from a pretrained checkpoint
    engine = InferenceEngine(config)

    print("\nEngine created successfully!")
    print(f"Model info: {engine.get_model_info()}")

    # Example of what you would do with a real model:
    # engine.load_model("/path/to/gpt2/checkpoint")
    # engine.load_tokenizer("/path/to/gpt2/tokenizer")

    print("\n" + "=" * 50)
    print("To use with a real model:")
    print("1. Download a model (e.g., from HuggingFace)")
    print("2. Load model: engine.load_model('/path/to/model')")
    print("3. Load tokenizer: engine.load_tokenizer('/path/to/tokenizer')")
    print("4. Generate text: result = engine.generate('Hello, world!')")
    print("5. Print result: print(result.text)")


def example_with_pretrained():
    """Example of how to use with a pretrained model."""

    # This would work if you have a model downloaded:
    """
    # Load GPT-2 from HuggingFace format
    engine = InferenceEngine.from_pretrained(
        model_path="/path/to/gpt2",
        checkpoint_format="huggingface"
    )

    # Warm up the model
    engine.warmup()

    # Generate text
    result = engine.generate(
        prompt="The future of artificial intelligence is",
        max_tokens=100,
        temperature=0.8,
        top_p=0.9
    )

    print(f"Generated text: {result.text}")
    print(f"Generation took {result.generation_time:.2f}s")
    print(f"Speed: {result.tokens_per_second:.1f} tokens/sec")

    # Batch generation
    prompts = [
        "Once upon a time",
        "The quick brown fox",
        "In a galaxy far, far away"
    ]

    batch_result = engine.generate(prompts, max_tokens=50)
    for i, result in enumerate(batch_result.results):
        print(f"Prompt {i+1}: {result.text}")

    # Streaming generation
    print("\nStreaming generation:")
    for token in engine.stream_generate("Tell me a story about", max_tokens=50):
        print(token, end="", flush=True)
    print()

    # Benchmark the model
    benchmark_results = engine.benchmark()
    print(f"\nBenchmark results:")
    for key, value in benchmark_results.items():
        print(f"  {key}: {value:.2f}")
    """

    print("Example code for pretrained models (commented out)")


if __name__ == "__main__":
    main()
    print("\n")
    example_with_pretrained()