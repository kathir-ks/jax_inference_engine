# Single-Host TPU Setup Guide

This guide covers setting up and using the JAX Inference Engine on single-host TPUs (TPU VMs with up to 8 chips).

## Overview

Single-host TPUs are ideal for:
- **Model inference** with models up to ~70B parameters
- **Development and testing** of TPU workloads
- **Cost-effective inference** for moderate throughput requirements
- **Prototyping** before scaling to multi-host setups

**Supported Configurations:**
- **TPU v5e**: v5litepod-1, v5litepod-4, v5litepod-8
- **TPU v6e**: v6e-1, v6e-4, v6e-8

## Creating Single-Host TPU VMs

### TPU v5e (Cost-Optimized)

#### v5litepod-8 (Recommended for most inference workloads)
```bash
export PROJECT_ID="your-project-id"
export TPU_NAME="inference-tpu-v5e"
export ZONE="us-east5-a"

gcloud compute tpus tpu-vm create ${TPU_NAME} \
  --zone=${ZONE} \
  --project=${PROJECT_ID} \
  --accelerator-type=v5litepod-8 \
  --version=v2-alpha-tpuv5-lite \
  --disk-size=100 \
  --preemptible  # Optional: 70% cost savings
```

#### v5litepod-4 (Smaller models, lower cost)
```bash
gcloud compute tpus tpu-vm create ${TPU_NAME} \
  --zone=${ZONE} \
  --project=${PROJECT_ID} \
  --accelerator-type=v5litepod-4 \
  --version=v2-alpha-tpuv5-lite
```

### TPU v6e (Latest Generation, Higher Performance)

#### v6e-8 (Best performance, higher cost)
```bash
gcloud compute tpus tpu-vm create ${TPU_NAME} \
  --zone=us-east1-d \
  --project=${PROJECT_ID} \
  --accelerator-type=v6e-8 \
  --version=v2-alpha-tpuv6e \
  --disk-size=200
```

### Using Queued Resources (Recommended for Production)

```bash
# Create queued resource for better availability
gcloud compute tpus queued-resources create ${TPU_NAME}-queued \
  --zone=${ZONE} \
  --project=${PROJECT_ID} \
  --accelerator-type=v5litepod-8 \
  --runtime-version=v2-alpha-tpuv5-lite \
  --node-id=${TPU_NAME}
```

## Connecting to TPU VM

```bash
# SSH to TPU VM
gcloud compute tpus tpu-vm ssh ${TPU_NAME} \
  --zone=${ZONE} \
  --project=${PROJECT_ID}

# SSH with port forwarding (for Jupyter/APIs)
gcloud compute tpus tpu-vm ssh ${TPU_NAME} \
  --zone=${ZONE} \
  --project=${PROJECT_ID} \
  --ssh-flag="-L 8000:localhost:8000"
```

## Installation on TPU VM

### Quick Setup Script

Create `setup_tpu.sh` on the TPU VM:

```bash
#!/bin/bash
set -e

echo "Setting up JAX Inference Engine on TPU..."

# Update system
sudo apt update && sudo apt install -y git python3-pip

# Install JAX with TPU support
pip install "jax[tpu]" -f https://storage.googleapis.com/jax-releases/libtpu_releases.html

# Clone and install inference engine
git clone https://github.com/your-repo/jax-inference-engine.git
cd jax-inference-engine
pip install -e ".[tpu]"

echo "Setup complete! Testing TPU access..."

python3 -c "
import jax
print(f'JAX devices: {jax.devices()}')
print(f'Device count: {jax.device_count()}')
print('TPU setup successful!')
"
```

Run setup:
```bash
chmod +x setup_tpu.sh
./setup_tpu.sh
```

## Single-Host Inference Configuration

### Basic Configuration

```python
from jax_inference_engine.core.config import EngineConfig, get_default_config
from jax_inference_engine import InferenceEngine
import jax

# Create TPU-optimized configuration
config = get_default_config("llama-7b")

# TPU-specific settings
config.hardware.device_type = "tpu"
config.hardware.num_devices = jax.device_count()
config.hardware.use_bfloat16 = True

# Optimize for single-host TPU
config.optimization.enable_jit = True
config.optimization.enable_xla = True
config.optimization.max_batch_size = 16  # Adjust based on model size
config.optimization.enable_kv_cache = True

# Memory settings for TPU
config.optimization.max_kv_cache_size_gb = 16.0  # TPU v5e has ~32GB HBM per chip

print(f"Configuration for {jax.device_count()} TPU devices")
```

### Model-Specific Configurations

#### For 7B Models (LLaMA, Qwen)
```python
config = get_default_config("llama-7b")
config.hardware.device_type = "tpu"
config.optimization.max_batch_size = 32
config.optimization.max_kv_cache_size_gb = 20.0
config.serving.max_concurrent_requests = 64
```

#### For 13B Models
```python
config = get_default_config("llama-13b")
config.hardware.device_type = "tpu"
config.optimization.max_batch_size = 16
config.optimization.max_kv_cache_size_gb = 16.0
config.serving.max_concurrent_requests = 32
```

#### For 70B Models (requires model parallelism)
```python
config = get_default_config("llama2-70b")
config.hardware.device_type = "tpu"
config.hardware.model_parallel_size = 8  # Use all 8 chips
config.optimization.max_batch_size = 4
config.optimization.max_kv_cache_size_gb = 8.0
config.serving.max_concurrent_requests = 8
```

## Loading and Running Models

### Basic Inference Example

```python
import jax
from jax_inference_engine import InferenceEngine

# Initialize engine
config = get_default_config("llama-7b")
config.hardware.device_type = "tpu"

engine = InferenceEngine(config)

# Load model (assuming you have a model checkpoint)
engine.load_model("/path/to/llama-7b-checkpoint", checkpoint_format="huggingface")
engine.load_tokenizer("/path/to/llama-7b-checkpoint")

# Warm up
print("Warming up model...")
engine.warmup()

# Generate text
result = engine.generate(
    "The future of artificial intelligence is",
    max_tokens=100,
    temperature=0.8
)

print(f"Generated: {result.text}")
print(f"Speed: {result.tokens_per_second:.1f} tokens/sec")
```

### Batch Inference

```python
# Batch inference for higher throughput
prompts = [
    "Once upon a time in a distant galaxy",
    "The key to machine learning is",
    "In the world of quantum computing",
    "The future of renewable energy involves"
]

batch_results = engine.generate(
    prompts,
    max_tokens=50,
    temperature=0.7,
    top_p=0.9
)

for i, result in enumerate(batch_results.results):
    print(f"Prompt {i+1}: {result.text[:50]}...")
    print(f"Speed: {result.tokens_per_second:.1f} tok/s")

print(f"Average speed: {batch_results.average_tokens_per_second:.1f} tok/s")
```

## Performance Optimization

### Memory Optimization

```python
# Monitor memory usage
memory_info = engine.get_model_info()
print(f"Model memory usage: {memory_info['memory_usage_mb']:.1f} MB")

# Optimize KV cache
if engine._kv_cache_manager:
    cache_stats = engine._kv_cache_manager.get_stats()
    print(f"KV cache memory: {cache_stats.total_memory_mb:.1f} MB")
    print(f"Active sequences: {cache_stats.active_sequences}")
```

### Compilation Optimization

```python
# Set XLA flags for better performance
import os
os.environ['XLA_FLAGS'] = (
    '--xla_tpu_enable_latency_hiding_scheduler=true '
    '--xla_tpu_enable_async_collective_fusion=true '
    '--xla_tpu_enable_data_parallel_all_reduce_opt=true'
)

# Restart JAX backend
jax.clear_caches()
```

### Benchmarking

```python
# Comprehensive benchmark
benchmark_results = engine.benchmark(
    prompt="The quick brown fox jumps over the lazy dog.",
    max_tokens=100,
    num_runs=10
)

print("Benchmark Results:")
for metric, value in benchmark_results.items():
    print(f"  {metric}: {value:.2f}")

# Memory benchmark
print(f"\nMemory Usage: {engine.get_model_info()['memory_usage_mb']:.1f} MB")
```

## Monitoring and Debugging

### Device Monitoring

```python
import jax

# Check device status
devices = jax.devices()
print(f"Available devices: {len(devices)}")

for i, device in enumerate(devices):
    print(f"Device {i}: {device}")
    print(f"  Platform: {device.platform}")
    print(f"  Device kind: {device.device_kind}")
```

### Performance Profiling

```python
# Enable profiling
import jax.profiler as profiler

# Start profiling
profiler.start_trace("/tmp/jax_profile")

# Run inference
result = engine.generate("Test prompt", max_tokens=50)

# Stop profiling
profiler.stop_trace()

print("Profile saved to /tmp/jax_profile")
print("View at: https://ui.perfetto.dev/")
```

### Debug Configuration

```python
# Enable debugging
import os
import jax

os.environ['JAX_LOG_LEVEL'] = 'INFO'
os.environ['XLA_FLAGS'] = '--xla_dump_to=/tmp/xla_dumps'

# Clear caches and restart
jax.clear_caches()

print("Debug mode enabled. XLA dumps in /tmp/xla_dumps")
```

## Common Issues and Solutions

### Issue 1: Out of Memory

**Symptoms:**
```
jaxlib.xla_extension.XlaRuntimeError: RESOURCE_EXHAUSTED: Out of memory
```

**Solutions:**
```python
# Reduce batch size
config.optimization.max_batch_size = 8

# Enable gradient checkpointing
config.optimization.enable_gradient_checkpointing = True

# Reduce KV cache size
config.optimization.max_kv_cache_size_gb = 8.0

# Enable KV quantization
config.optimization.enable_kv_quantization = True
config.optimization.kv_quantization_bits = 8
```

### Issue 2: Slow Compilation

**Symptoms:**
- Long initial delays before inference starts

**Solutions:**
```python
# Enable compilation cache
config.optimization.compilation_cache = True

# Warm up with shorter sequences first
engine.warmup("Short prompt")  # Compile with minimal input

# Use persistent cache directory
os.environ['JAX_COMPILATION_CACHE_DIR'] = '/tmp/jax_cache'
```

### Issue 3: Poor Performance

**Solutions:**
```python
# Ensure bfloat16 is enabled
config.model.dtype = "bfloat16"
config.hardware.use_bfloat16 = True

# Optimize XLA flags
os.environ['XLA_FLAGS'] = (
    '--xla_tpu_enable_latency_hiding_scheduler=true '
    '--xla_tpu_enable_async_collective_fusion=true'
)

# Use appropriate batch sizes
config.optimization.max_batch_size = 16  # Tune based on model
```

## Cleanup

```bash
# Delete TPU VM when done
gcloud compute tpus tpu-vm delete ${TPU_NAME} \
  --zone=${ZONE} \
  --project=${PROJECT_ID}

# Delete queued resource if used
gcloud compute tpus queued-resources delete ${TPU_NAME}-queued \
  --zone=${ZONE} \
  --project=${PROJECT_ID}
```

## Next Steps

- **Scale Up**: [Multi-Host TPU Setup](MULTI_HOST_TPU.md) for larger models
- **Production**: [Production Deployment Guide](TPU_PRODUCTION.md)
- **Advanced Inference**: [TPU Inference Optimization](TPU_INFERENCE.md)

## Reference

### Useful Commands
```bash
# List available TPU types
gcloud compute tpus accelerator-types list --zone=${ZONE}

# Check TPU status
gcloud compute tpus tpu-vm describe ${TPU_NAME} --zone=${ZONE}

# Monitor TPU utilization
watch -n 1 'gcloud compute tpus tpu-vm ssh ${TPU_NAME} --zone=${ZONE} --command="python3 -c \"import jax; print(f\\\"Devices: {len(jax.devices())}\\\"); jax.device_put(jax.numpy.ones(1000))\""'
```

### Resource Limits
- **v5litepod-8**: ~32GB HBM per chip, 256GB total
- **v6e-8**: Higher memory and performance than v5e
- **Max single-host inference**: ~70B parameter models