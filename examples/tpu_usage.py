"""TPU usage examples for JAX Inference Engine."""

import jax
import jax.numpy as jnp
import time
from jax_inference_engine import InferenceEngine
from jax_inference_engine.core.config import get_default_config


def check_tpu_availability():
    """Check if TPU is available and print device information."""

    print("TPU Device Information")
    print("=" * 40)

    # Check available devices
    devices = jax.devices()
    print(f"Total devices: {len(devices)}")

    tpu_devices = [d for d in devices if d.platform == 'tpu']
    print(f"TPU devices: {len(tpu_devices)}")

    if tpu_devices:
        print("\nTPU Details:")
        for i, device in enumerate(tpu_devices):
            print(f"  Device {i}: {device}")
            print(f"    Platform: {device.platform}")
            print(f"    Device kind: {device.device_kind}")
    else:
        print("❌ No TPU devices found!")
        print("Make sure you're running on a TPU VM with JAX[tpu] installed.")
        return False

    # Multi-host check
    try:
        process_count = jax.process_count()
        process_index = jax.process_index()
        print(f"\nMulti-host info:")
        print(f"  Process index: {process_index}")
        print(f"  Total processes: {process_count}")

        if process_count > 1:
            print("  Running in multi-host mode")
        else:
            print("  Running in single-host mode")
    except:
        print("  Single-host mode (no distributed setup)")

    return True


def single_host_tpu_example():
    """Example of using single-host TPU (≤8 chips)."""

    print("\n" + "=" * 50)
    print("Single-Host TPU Example")
    print("=" * 50)

    if not check_tpu_availability():
        return

    # Create TPU-optimized configuration
    config = get_default_config("llama-7b")
    config.hardware.device_type = "tpu"
    config.hardware.num_devices = jax.device_count()
    config.hardware.use_bfloat16 = True

    # Optimize for single-host TPU
    config.optimization.enable_jit = True
    config.optimization.max_batch_size = 16
    config.optimization.enable_kv_cache = True
    config.optimization.max_kv_cache_size_gb = 20.0

    print(f"Configuration created for {config.hardware.num_devices} TPU devices")

    # Note: In a real scenario, you would load an actual model
    print("\n💡 To use with a real model:")
    print("1. engine = InferenceEngine(config)")
    print("2. engine.load_model('/path/to/llama-7b')")
    print("3. engine.load_tokenizer('/path/to/llama-7b')")
    print("4. engine.warmup()")
    print("5. result = engine.generate('Your prompt here')")


def multi_host_tpu_example():
    """Example of using multi-host TPU (16+ chips)."""

    print("\n" + "=" * 50)
    print("Multi-Host TPU Example")
    print("=" * 50)

    # Initialize distributed JAX (required for multi-host)
    try:
        jax.distributed.initialize()
        print("✅ JAX distributed initialized")
    except:
        print("ℹ️  JAX distributed already initialized or single-host")

    if not check_tpu_availability():
        return

    process_index = jax.process_index()

    # Configuration for large model on multi-host TPU
    config = get_default_config("llama2-70b")
    config.hardware.device_type = "tpu"
    config.hardware.num_devices = jax.device_count()  # Total across all hosts

    # Model parallelism across multiple chips
    config.hardware.model_parallel_size = min(16, jax.device_count())
    config.hardware.data_parallel_size = jax.device_count() // config.hardware.model_parallel_size

    print(f"Process {process_index}: Configuration for {jax.device_count()} total TPU devices")
    print(f"Model parallel size: {config.hardware.model_parallel_size}")
    print(f"Data parallel size: {config.hardware.data_parallel_size}")

    # Multi-host coordination example
    def demonstrate_coordination():
        """Show how processes coordinate in multi-host setup."""

        # Create a simple array on each process
        local_data = jnp.array([process_index])

        # Gather data from all processes
        try:
            all_data = jax.experimental.multihost_utils.process_allgather(local_data)
            if process_index == 0:  # Only process 0 prints to avoid duplicates
                print(f"Data from all processes: {all_data}")
        except:
            print("Multi-host communication not available")

    demonstrate_coordination()

    print(f"\nProcess {process_index}: Ready for multi-host inference!")

    print("\n💡 To run multi-host inference:")
    print("1. Run this script simultaneously on ALL hosts")
    print("2. Load the same model on all hosts")
    print("3. Use the same prompts on all hosts for synchronized generation")


def tpu_performance_test():
    """Test basic TPU performance."""

    print("\n" + "=" * 50)
    print("TPU Performance Test")
    print("=" * 50)

    if not check_tpu_availability():
        return

    # Test 1: Simple computation
    print("Test 1: Basic TPU computation")

    @jax.jit
    def matrix_multiply(x, y):
        return jnp.dot(x, y)

    # Create test matrices
    size = 1000
    a = jnp.ones((size, size), dtype=jnp.bfloat16)
    b = jnp.ones((size, size), dtype=jnp.bfloat16)

    # Warm up
    _ = matrix_multiply(a, b)

    # Time the computation
    start_time = time.time()
    result = matrix_multiply(a, b)
    result.block_until_ready()  # Wait for computation to complete
    end_time = time.time()

    computation_time = end_time - start_time
    flops = 2 * size * size * size  # Matrix multiply FLOPs
    tflops = flops / computation_time / 1e12

    print(f"Matrix multiply ({size}x{size}): {computation_time:.3f}s")
    print(f"Performance: {tflops:.2f} TFLOPS")

    # Test 2: Memory bandwidth
    print("\nTest 2: Memory bandwidth")

    @jax.jit
    def memory_copy(x):
        return x + 1

    large_size = 10000
    large_array = jnp.ones(large_size * large_size, dtype=jnp.bfloat16)

    # Warm up
    _ = memory_copy(large_array)

    # Time memory operation
    start_time = time.time()
    result = memory_copy(large_array)
    result.block_until_ready()
    end_time = time.time()

    memory_time = end_time - start_time
    bytes_processed = large_array.size * large_array.dtype.itemsize * 2  # Read + write
    bandwidth_gbps = bytes_processed / memory_time / 1e9

    print(f"Memory operation: {memory_time:.3f}s")
    print(f"Bandwidth: {bandwidth_gbps:.1f} GB/s")


def tpu_optimization_tips():
    """Print TPU optimization tips."""

    print("\n" + "=" * 50)
    print("TPU Optimization Tips")
    print("=" * 50)

    tips = [
        "💡 Use bfloat16 for best TPU performance",
        "🔧 Enable JIT compilation with @jax.jit",
        "📊 Use large batch sizes to maximize throughput",
        "🔄 Implement KV caching for autoregressive generation",
        "⚡ Compile functions once, run many times",
        "🎯 Profile with JAX profiler to find bottlenecks",
        "🌐 Use model parallelism for large models",
        "📈 Monitor TPU utilization during inference",
        "💾 Quantize KV cache to save memory",
        "🔀 Use continuous batching for better utilization",
    ]

    for i, tip in enumerate(tips, 1):
        print(f"{i:2d}. {tip}")

    print("\n📚 Environment Variables for TPU:")
    env_vars = [
        "XLA_FLAGS='--xla_tpu_enable_latency_hiding_scheduler=true'",
        "TPU_ML_PLATFORM='true'",
        "JAX_LOG_LEVEL='INFO'  # For debugging",
    ]

    for var in env_vars:
        print(f"    export {var}")


def main():
    """Main function to run all TPU examples."""

    print("JAX Inference Engine - TPU Usage Examples")
    print("=" * 60)

    # Check TPU availability first
    if not check_tpu_availability():
        print("\n❌ TPU not available. Please run this on a TPU VM.")
        print("\n📋 To set up TPU:")
        print("1. Create TPU VM: gcloud compute tpus tpu-vm create ...")
        print("2. Install JAX[tpu]: pip install 'jax[tpu]' -f https://...")
        print("3. Run this script on the TPU VM")
        return

    try:
        # Run examples
        single_host_tpu_example()

        # Only run multi-host example if we have multiple processes
        if jax.device_count() > 8:
            multi_host_tpu_example()

        tpu_performance_test()
        tpu_optimization_tips()

        print("\n✅ TPU examples completed successfully!")

    except Exception as e:
        print(f"\n❌ Error running TPU examples: {e}")
        print("Check your TPU setup and JAX installation")


if __name__ == "__main__":
    main()