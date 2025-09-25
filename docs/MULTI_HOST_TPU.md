# Multi-Host TPU Setup Guide

This guide covers setting up and using the JAX Inference Engine on multi-host TPUs (TPU slices with multiple VMs and 16+ chips).

## Overview

Multi-host TPUs are required for:
- **Large models** (70B+ parameters) that don't fit on single host
- **High-throughput inference** with massive parallelism
- **Research workloads** requiring distributed computation
- **Production inference** at scale

**Supported Configurations:**
- **TPU v5e**: v5litepod-16, v5litepod-32, v5litepod-64, v5litepod-128, v5litepod-256
- **TPU v6e**: v6e-16, v6e-32, v6e-64, v6e-128, v6e-256

## Multi-Host Architecture

```
┌─────────────────────────────────────────────────┐
│                TPU Slice                        │
│  ┌─────────┐  ┌─────────┐  ┌─────────┐        │
│  │ Host 0  │  │ Host 1  │  │ Host N  │        │
│  │8 Chips  │  │8 Chips  │  │8 Chips  │        │
│  │(VM-0)   │  │(VM-1)   │  │(VM-N)   │        │
│  └─────────┘  └─────────┘  └─────────┘        │
│       │            │            │             │
│  ┌──────────────────────────────────────────┐  │
│  │        High-Speed ICI Network           │  │
│  └──────────────────────────────────────────┘  │
└─────────────────────────────────────────────────┘
```

Each host manages 8 TPU chips connected via high-speed Inter-Chip Interconnect (ICI).

## Creating Multi-Host TPU Slices

### TPU v5e (Cost-Optimized)

#### v5litepod-16 (2 hosts, 16 chips)
```bash
export PROJECT_ID="your-project-id"
export TPU_NAME="inference-slice-v5e-16"
export ZONE="us-east5-b"

gcloud compute tpus tpu-vm create ${TPU_NAME} \
  --zone=${ZONE} \
  --project=${PROJECT_ID} \
  --accelerator-type=v5litepod-16 \
  --version=v2-alpha-tpuv5-lite \
  --disk-size=200
```

#### v5litepod-32 (4 hosts, 32 chips)
```bash
gcloud compute tpus tpu-vm create ${TPU_NAME} \
  --zone=${ZONE} \
  --project=${PROJECT_ID} \
  --accelerator-type=v5litepod-32 \
  --version=v2-alpha-tpuv5-lite \
  --disk-size=200
```

#### v5litepod-256 (32 hosts, 256 chips)
```bash
# Use queued resources for large slices
gcloud compute tpus queued-resources create ${TPU_NAME}-queued \
  --zone=${ZONE} \
  --project=${PROJECT_ID} \
  --accelerator-type=v5litepod-256 \
  --runtime-version=v2-alpha-tpuv5-lite \
  --node-id=${TPU_NAME}
```

### TPU v6e (High Performance)

#### v6e-32 (4 hosts, 32 chips)
```bash
gcloud compute tpus tpu-vm create ${TPU_NAME} \
  --zone=us-east1-d \
  --project=${PROJECT_ID} \
  --accelerator-type=v6e-32 \
  --version=v2-alpha-tpuv6e \
  --disk-size=300
```

## Multi-Host Installation

### Install on All Hosts

```bash
# Install JAX and dependencies on all hosts simultaneously
gcloud compute tpus tpu-vm ssh ${TPU_NAME} \
  --zone=${ZONE} \
  --project=${PROJECT_ID} \
  --worker=all \
  --command='
    pip install "jax[tpu]" -f https://storage.googleapis.com/jax-releases/libtpu_releases.html &&
    pip install flax>=0.9.0 optax>=0.2.0 chex>=0.1.86 orbax-checkpoint>=0.5.0
  '
```

### Setup Script for Multi-Host

Create `multi_host_setup.sh`:

```bash
#!/bin/bash
set -e

echo "Setting up multi-host JAX Inference Engine..."

# Update system
sudo apt update && sudo apt install -y git python3-pip

# Install JAX with TPU support
pip install "jax[tpu]" -f https://storage.googleapis.com/jax-releases/libtpu_releases.html

# Install inference engine
git clone https://github.com/your-repo/jax-inference-engine.git
cd jax-inference-engine
pip install -e ".[tpu]"

echo "Multi-host setup complete on $(hostname)!"
```

Deploy to all hosts:
```bash
# Copy setup script to all hosts
gcloud compute tpus tpu-vm scp multi_host_setup.sh ${TPU_NAME}: \
  --zone=${ZONE} \
  --project=${PROJECT_ID} \
  --worker=all

# Execute on all hosts
gcloud compute tpus tpu-vm ssh ${TPU_NAME} \
  --zone=${ZONE} \
  --project=${PROJECT_ID} \
  --worker=all \
  --command='chmod +x multi_host_setup.sh && ./multi_host_setup.sh'
```

## Multi-Host JAX Configuration

### Distributed Initialization

The key requirement for multi-host JAX is calling `jax.distributed.initialize()` on all hosts:

```python
import jax
import jax.numpy as jnp
import os

# Initialize distributed JAX
# This must be called before any JAX operations
jax.distributed.initialize()

# Check multi-host setup
print(f"Global device count: {jax.device_count()}")
print(f"Local device count: {jax.local_device_count()}")
print(f"Process index: {jax.process_index()}")
print(f"Process count: {jax.process_count()}")

# Verify all devices
devices = jax.devices()
print(f"All devices: {devices}")
local_devices = jax.local_devices()
print(f"Local devices: {local_devices}")
```

### Model Sharding Configuration

```python
from jax_inference_engine.core.config import EngineConfig
import jax.sharding as sharding

# Create multi-host configuration
config = get_default_config("llama2-70b")

# Multi-host hardware settings
config.hardware.device_type = "tpu"
config.hardware.num_devices = jax.device_count()  # Total across all hosts
config.hardware.model_parallel_size = 16  # Shard across 16 chips
config.hardware.data_parallel_size = 2   # Data parallel across remaining chips

# Optimization for multi-host
config.optimization.enable_jit = True
config.optimization.compilation_cache = True
config.optimization.max_batch_size = 8  # Per host
config.optimization.enable_kv_cache = True
config.optimization.max_kv_cache_size_gb = 64.0  # Total across slice

print(f"Configuration for {jax.device_count()} TPU devices across {jax.process_count()} hosts")
```

### Advanced Sharding Strategy

```python
import jax.sharding as sharding
from jax.experimental import mesh_utils

# Create device mesh for model parallelism
devices = mesh_utils.create_device_mesh((4, 8))  # 4 hosts x 8 chips per host
mesh = sharding.Mesh(devices, ('hosts', 'chips'))

# Define sharding specifications
model_sharding = sharding.PartitionSpec('chips', None)  # Shard model across chips
data_sharding = sharding.PartitionSpec('hosts', None)   # Batch across hosts

print(f"Device mesh shape: {devices.shape}")
print(f"Mesh axes: {mesh.axis_names}")
```

## Multi-Host Inference Engine

### Creating the Engine

```python
from jax_inference_engine import InferenceEngine
import jax

# CRITICAL: Initialize distributed JAX first
jax.distributed.initialize()

# Configure for multi-host
config = get_default_config("llama2-70b")
config.hardware.device_type = "tpu"
config.hardware.num_devices = jax.device_count()

# Sharding configuration for 70B model
config.hardware.model_parallel_size = min(16, jax.device_count())
config.hardware.data_parallel_size = jax.device_count() // config.hardware.model_parallel_size

# Create engine (same on all hosts)
engine = InferenceEngine(config)

print(f"Engine created on process {jax.process_index()}/{jax.process_count()}")
```

### Loading Models with Sharding

```python
# Load model with automatic sharding
engine.load_model(
    "/path/to/llama2-70b-checkpoint",
    checkpoint_format="huggingface"
)

engine.load_tokenizer("/path/to/llama2-70b-checkpoint")

# Warm up (runs on all hosts)
print("Warming up model...")
engine.warmup()

# Check model distribution
model_info = engine.get_model_info()
print(f"Model parameters: {model_info['num_parameters']:,}")
print(f"Memory usage: {model_info['memory_usage_mb']:.1f} MB")
```

## Multi-Host Inference Patterns

### Coordinated Generation

All hosts run the same code, with JAX handling synchronization:

```python
# Run this exact code on ALL hosts
def multi_host_generate(prompt):
    # Each host processes the same prompt
    result = engine.generate(
        prompt,
        max_tokens=100,
        temperature=0.8
    )

    # Only process 0 prints result to avoid duplicates
    if jax.process_index() == 0:
        print(f"Generated: {result.text}")
        print(f"Speed: {result.tokens_per_second:.1f} tok/s")

    return result

# Execute on all hosts
result = multi_host_generate("The future of AI is")
```

### Batch Distribution

Distribute different prompts across hosts:

```python
import jax

def distributed_batch_generate(all_prompts):
    """Distribute batch across hosts for parallel processing."""

    process_idx = jax.process_index()
    num_processes = jax.process_count()

    # Split prompts across processes
    prompts_per_process = len(all_prompts) // num_processes
    start_idx = process_idx * prompts_per_process
    end_idx = start_idx + prompts_per_process

    if process_idx == num_processes - 1:
        end_idx = len(all_prompts)  # Last process handles remainder

    local_prompts = all_prompts[start_idx:end_idx]

    print(f"Process {process_idx}: handling {len(local_prompts)} prompts")

    # Generate on local prompts
    local_results = []
    for prompt in local_prompts:
        result = engine.generate(prompt, max_tokens=50)
        local_results.append(result)

    # Gather results (simplified - in practice, use proper JAX collective ops)
    return local_results

# Example usage
if jax.process_index() == 0:
    all_prompts = [
        "Once upon a time",
        "The key to success",
        "In the future",
        "The best way to",
        # ... more prompts
    ]
else:
    all_prompts = None

# Broadcast prompts to all hosts (simplified)
results = distributed_batch_generate(all_prompts or [])
```

## Synchronization and Communication

### Host Coordination

```python
import jax

def synchronize_hosts():
    """Ensure all hosts are at the same point."""
    # Create a simple synchronization barrier
    dummy = jax.numpy.array([jax.process_index()])

    # All-gather creates a synchronization point
    all_indices = jax.experimental.multihost_utils.process_allgather(dummy)

    print(f"Synchronized with processes: {all_indices}")

# Use before critical operations
synchronize_hosts()
```

### Data Broadcasting

```python
def broadcast_from_host0(data):
    """Broadcast data from host 0 to all other hosts."""
    if jax.process_index() == 0:
        # Host 0 has the data
        return jax.experimental.multihost_utils.broadcast_one_to_all(data)
    else:
        # Other hosts receive
        return jax.experimental.multihost_utils.broadcast_one_to_all(None)

# Example: broadcast configuration
if jax.process_index() == 0:
    config_data = {"temperature": 0.8, "max_tokens": 100}
else:
    config_data = None

shared_config = broadcast_from_host0(config_data)
```

## Performance Optimization

### Communication-Efficient Patterns

```python
# Minimize cross-host communication
def efficient_inference(prompt):
    # Run inference with minimal host synchronization
    with jax.spmd_mode('allow_all'):
        result = engine.generate(
            prompt,
            max_tokens=100,
            do_sample=True,  # Reduces synchronization needs
        )
    return result
```

### Memory Management

```python
# Optimize memory across hosts
def optimize_memory():
    # Clear compilation caches periodically
    jax.clear_caches()

    # Optimize KV cache per host
    if engine._kv_cache_manager:
        engine._kv_cache_manager.optimize_memory()

    print(f"Memory optimized on process {jax.process_index()}")

# Run on all hosts
optimize_memory()
```

## Deployment Scripts

### Multi-Host Launcher

Create `launch_multi_host.py`:

```python
#!/usr/bin/env python3
"""
Multi-host inference launcher.
Run this script on ALL hosts simultaneously.
"""

import jax
import sys
import os
from jax_inference_engine import InferenceEngine
from jax_inference_engine.core.config import get_default_config

def main():
    # Initialize distributed JAX
    jax.distributed.initialize()

    process_idx = jax.process_index()
    num_processes = jax.process_count()

    print(f"Process {process_idx}/{num_processes} starting...")

    # Configuration
    config = get_default_config("llama2-70b")
    config.hardware.device_type = "tpu"
    config.hardware.model_parallel_size = 16

    # Create engine
    engine = InferenceEngine(config)

    # Load model
    model_path = sys.argv[1] if len(sys.argv) > 1 else "/path/to/model"
    engine.load_model(model_path)
    engine.load_tokenizer(model_path)

    print(f"Process {process_idx}: Model loaded, warming up...")
    engine.warmup()

    # Simple inference loop
    while True:
        if process_idx == 0:
            prompt = input("Enter prompt (or 'quit'): ")
            if prompt.lower() == 'quit':
                break
        else:
            prompt = "test"  # Other processes run dummy inference

        result = engine.generate(prompt, max_tokens=50)

        if process_idx == 0:
            print(f"Generated: {result.text}")

if __name__ == "__main__":
    main()
```

### Launch Script

Create `run_multi_host.sh`:

```bash
#!/bin/bash

export TPU_NAME="your-tpu-slice"
export ZONE="us-east5-b"
export PROJECT_ID="your-project-id"

# Launch on all hosts
gcloud compute tpus tpu-vm ssh ${TPU_NAME} \
  --zone=${ZONE} \
  --project=${PROJECT_ID} \
  --worker=all \
  --command="cd jax-inference-engine && python3 launch_multi_host.py /path/to/model"
```

## Monitoring and Debugging

### Multi-Host Monitoring

```python
def monitor_all_hosts():
    """Monitor performance across all hosts."""
    process_idx = jax.process_index()

    # Get local metrics
    model_info = engine.get_model_info()
    local_memory = model_info.get('memory_usage_mb', 0)

    # Simple all-gather for monitoring
    memory_data = jax.numpy.array([local_memory])
    all_memory = jax.experimental.multihost_utils.process_allgather(memory_data)

    if process_idx == 0:
        print(f"Memory usage across hosts: {all_memory} MB")
        print(f"Total memory: {jax.numpy.sum(all_memory):.1f} MB")

# Monitor periodically
monitor_all_hosts()
```

### Debugging Multi-Host Issues

```python
def debug_multi_host():
    """Debug multi-host setup."""
    import jax

    print(f"Process {jax.process_index()}/{jax.process_count()}")
    print(f"Local devices: {len(jax.local_devices())}")
    print(f"Global devices: {jax.device_count()}")

    # Test simple computation
    x = jax.numpy.ones(100)
    result = jax.numpy.sum(x)
    print(f"Test computation result: {result}")

    # Test cross-host communication
    test_data = jax.numpy.array([jax.process_index()])
    gathered = jax.experimental.multihost_utils.process_allgather(test_data)
    print(f"All-gather result: {gathered}")

debug_multi_host()
```

## Common Issues and Solutions

### Issue 1: Initialization Hang

**Symptoms:**
- `jax.distributed.initialize()` hangs
- Processes don't detect each other

**Solutions:**
```bash
# Check that all hosts are accessible
gcloud compute tpus tpu-vm ssh ${TPU_NAME} --zone=${ZONE} --worker=all --command="hostname"

# Ensure same JAX version on all hosts
gcloud compute tpus tpu-vm ssh ${TPU_NAME} --zone=${ZONE} --worker=all --command="python3 -c 'import jax; print(jax.__version__)'"

# Restart TPU slice if needed
gcloud compute tpus tpu-vm stop ${TPU_NAME} --zone=${ZONE}
gcloud compute tpus tpu-vm start ${TPU_NAME} --zone=${ZONE}
```

### Issue 2: Synchronization Errors

**Symptoms:**
```
RuntimeError: Synchronization error between processes
```

**Solutions:**
```python
# Add explicit synchronization points
import jax

def sync_point():
    dummy = jax.numpy.array([1])
    jax.experimental.multihost_utils.process_allgather(dummy)

# Use before collective operations
sync_point()
result = engine.generate(prompt)
```

### Issue 3: Memory Imbalance

**Solutions:**
```python
# Ensure even sharding
config.hardware.model_parallel_size = 16  # Must divide total devices evenly
config.hardware.data_parallel_size = jax.device_count() // 16

# Monitor per-host memory
def check_memory_balance():
    local_memory = get_memory_usage()
    all_memory = jax.experimental.multihost_utils.process_allgather(
        jax.numpy.array([local_memory])
    )
    if jax.process_index() == 0:
        print(f"Memory usage: {all_memory}")
```

## Cleanup

```bash
# Stop all hosts
gcloud compute tpus tpu-vm stop ${TPU_NAME} --zone=${ZONE}

# Delete TPU slice
gcloud compute tpus tpu-vm delete ${TPU_NAME} --zone=${ZONE}

# Delete queued resource if used
gcloud compute tpus queued-resources delete ${TPU_NAME}-queued --zone=${ZONE}
```

## Performance Guidelines

### Optimal Configurations

| Model Size | TPU Slice | Model Parallel | Data Parallel | Batch Size | Expected TPS |
|------------|-----------|----------------|---------------|------------|--------------|
| 7B         | v5e-16    | 2             | 8             | 64         | ~1000        |
| 13B        | v5e-16    | 4             | 4             | 32         | ~800         |
| 30B        | v5e-32    | 8             | 4             | 16         | ~600         |
| 70B        | v5e-32    | 16            | 2             | 8          | ~400         |
| 175B       | v5e-64    | 32            | 2             | 4          | ~200         |

*TPS = Tokens Per Second (approximate, varies by sequence length and complexity)

## Next Steps

- **Production Setup**: [Production Deployment Guide](TPU_PRODUCTION.md)
- **Advanced Optimization**: [TPU Inference Optimization](TPU_INFERENCE.md)
- **Monitoring**: Set up comprehensive monitoring and alerting