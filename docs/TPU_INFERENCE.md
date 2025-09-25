# TPU Inference Engine Integration Guide

This guide covers optimizing the JAX Inference Engine specifically for TPU inference workloads, including sharding strategies, memory optimization, and performance tuning.

## Overview

TPU-optimized inference requires:
- **Proper model sharding** across TPU cores
- **Memory-efficient KV caching** within TPU HBM limits
- **Optimized compilation** for TPU architecture
- **Effective batching** to maximize throughput

## TPU-Specific Engine Configuration

### Basic TPU Configuration

```python
from jax_inference_engine.core.config import EngineConfig, ModelConfig, HardwareConfig, OptimizationConfig
from jax_inference_engine import InferenceEngine
import jax

def create_tpu_config(model_name="llama-7b", tpu_type="single-host"):
    """Create TPU-optimized configuration."""

    config = get_default_config(model_name)

    # TPU Hardware Settings
    config.hardware = HardwareConfig(
        device_type="tpu",
        num_devices=jax.device_count(),
        use_bfloat16=True,  # TPUs excel with bfloat16
        enable_mixed_precision=True,
        gpu_memory_fraction=1.0,  # N/A for TPU but kept for compatibility
    )

    # TPU-Optimized Settings
    config.optimization = OptimizationConfig(
        enable_jit=True,
        enable_xla=True,
        compilation_cache=True,
        enable_kv_cache=True,
        kv_cache_dtype="bfloat16",
        max_kv_cache_size_gb=calculate_tpu_cache_size(jax.device_count()),
        max_batch_size=calculate_optimal_batch_size(model_name, jax.device_count()),
        enable_dynamic_batching=True,
        memory_efficient_attention=True,
    )

    # Model settings for TPU
    config.model.dtype = "bfloat16"
    config.model.param_dtype = "bfloat16"

    # Set sharding strategy
    if tpu_type == "multi-host" or jax.device_count() > 8:
        config.hardware.model_parallel_size = min(16, jax.device_count())
        config.hardware.data_parallel_size = jax.device_count() // config.hardware.model_parallel_size
    else:
        # Single-host optimization
        config.hardware.model_parallel_size = min(8, jax.device_count())
        config.hardware.data_parallel_size = 1

    return config

def calculate_tpu_cache_size(num_devices):
    """Calculate optimal KV cache size for TPU."""
    # TPU v5e: ~32GB HBM per chip
    # TPU v6e: ~32GB+ HBM per chip
    memory_per_chip_gb = 30  # Conservative estimate
    total_memory_gb = memory_per_chip_gb * num_devices
    # Use 40% of total memory for KV cache
    return total_memory_gb * 0.4

def calculate_optimal_batch_size(model_name, num_devices):
    """Calculate optimal batch size based on model and TPU count."""
    base_sizes = {
        "gpt2": 64,
        "llama-7b": 32,
        "llama-13b": 16,
        "llama-30b": 8,
        "llama2-70b": 4,
        "qwen-7b": 32,
        "qwen2.5-7b": 24,
    }

    base_batch = base_sizes.get(model_name, 16)
    # Scale with device count for data parallelism
    return base_batch * max(1, num_devices // 8)
```

### Advanced Sharding Configuration

```python
import jax.sharding as sharding
from jax.experimental import mesh_utils
import jax.numpy as jnp

class TPUShardingManager:
    """Manages model sharding strategies for TPU inference."""

    def __init__(self, config: EngineConfig):
        self.config = config
        self.num_devices = config.hardware.num_devices
        self.model_parallel_size = config.hardware.model_parallel_size
        self.data_parallel_size = config.hardware.data_parallel_size

        # Create device mesh
        self.setup_device_mesh()

    def setup_device_mesh(self):
        """Set up device mesh for sharding."""
        if jax.process_count() > 1:  # Multi-host
            # Create 2D mesh: hosts x chips_per_host
            hosts = jax.process_count()
            chips_per_host = jax.local_device_count()
            devices = mesh_utils.create_device_mesh((hosts, chips_per_host))
            self.mesh = sharding.Mesh(devices, ('hosts', 'chips'))
        else:  # Single-host
            # Create 1D mesh across all local devices
            devices = jnp.array(jax.local_devices())
            if self.model_parallel_size > 1:
                # Reshape for model parallelism
                mp_size = self.model_parallel_size
                dp_size = self.data_parallel_size
                devices = devices.reshape((dp_size, mp_size))
                self.mesh = sharding.Mesh(devices, ('data', 'model'))
            else:
                self.mesh = sharding.Mesh(devices, ('data',))

        print(f"Created mesh with shape {self.mesh.devices.shape} and axes {self.mesh.axis_names}")

    def get_parameter_sharding(self, param_name: str, param_shape: tuple):
        """Get sharding spec for model parameters."""

        if 'embed' in param_name:
            # Embedding layers: shard vocabulary dimension
            return sharding.PartitionSpec('model', None)

        elif any(x in param_name for x in ['q_proj', 'k_proj', 'v_proj']):
            # Attention projections: shard output dimension
            return sharding.PartitionSpec(None, 'model')

        elif 'o_proj' in param_name:
            # Output projection: shard input dimension
            return sharding.PartitionSpec('model', None)

        elif any(x in param_name for x in ['gate_proj', 'up_proj']):
            # MLP up projections: shard output dimension
            return sharding.PartitionSpec(None, 'model')

        elif 'down_proj' in param_name:
            # MLP down projection: shard input dimension
            return sharding.PartitionSpec('model', None)

        elif 'lm_head' in param_name:
            # Language model head: shard vocabulary
            return sharding.PartitionSpec('model', None)

        else:
            # Default: replicate across all devices
            return sharding.PartitionSpec()

    def get_activation_sharding(self, tensor_name: str):
        """Get sharding spec for activations."""

        if 'input_ids' in tensor_name:
            # Input tokens: batch dimension across data parallel
            return sharding.PartitionSpec('data', None)

        elif 'attention_mask' in tensor_name:
            return sharding.PartitionSpec('data', None)

        elif 'hidden_states' in tensor_name:
            # Hidden states: batch across data, features potentially across model
            return sharding.PartitionSpec('data', None)

        elif any(x in tensor_name for x in ['key', 'value']):
            # KV cache: batch across data, heads across model
            if len(self.mesh.axis_names) > 1:
                return sharding.PartitionSpec('data', 'model', None, None)
            else:
                return sharding.PartitionSpec('data', None, None, None)

        else:
            return sharding.PartitionSpec('data')
```

## Memory-Optimized KV Caching for TPU

### TPU-Specific KV Cache Implementation

```python
import jax.numpy as jnp
from typing import Dict, Optional, Tuple
import chex

class TPUKVCacheManager:
    """TPU-optimized KV cache with HBM-aware memory management."""

    def __init__(self, config: OptimizationConfig, hardware_config: HardwareConfig):
        self.config = config
        self.hardware_config = hardware_config
        self.dtype = getattr(jnp, config.kv_cache_dtype)

        # TPU-specific settings
        self.hbm_limit_gb = 30.0 * hardware_config.num_devices  # Conservative HBM limit
        self.cache_limit_gb = config.max_kv_cache_size_gb

        # Cache storage
        self.active_caches: Dict[str, Dict] = {}
        self.memory_usage = 0.0

        print(f"TPU KV Cache Manager: {self.cache_limit_gb:.1f}GB limit across {hardware_config.num_devices} devices")

    def create_cache_entry(
        self,
        sequence_id: str,
        max_seq_len: int,
        num_layers: int,
        num_heads: int,
        head_dim: int,
        sharding_spec: Optional[sharding.PartitionSpec] = None
    ):
        """Create TPU-optimized cache entry with proper sharding."""

        # Calculate memory requirement
        cache_shape = (max_seq_len, num_heads, head_dim)
        memory_per_layer_mb = (
            2 * jnp.prod(jnp.array(cache_shape)) * self.dtype.itemsize / (1024 * 1024)
        )
        total_memory_mb = memory_per_layer_mb * num_layers

        if self.memory_usage + total_memory_mb > self.cache_limit_gb * 1024:
            self._evict_lru_entries(total_memory_mb)

        # Create sharded cache arrays
        cache_entry = {}
        for layer_idx in range(num_layers):
            if sharding_spec:
                # Create sharded arrays
                key_array = jax.device_put(
                    jnp.zeros(cache_shape, dtype=self.dtype),
                    sharding.NamedSharding(self.mesh, sharding_spec)
                )
                value_array = jax.device_put(
                    jnp.zeros(cache_shape, dtype=self.dtype),
                    sharding.NamedSharding(self.mesh, sharding_spec)
                )
            else:
                # Replicated arrays
                key_array = jnp.zeros(cache_shape, dtype=self.dtype)
                value_array = jnp.zeros(cache_shape, dtype=self.dtype)

            cache_entry[layer_idx] = {
                "key": key_array,
                "value": value_array,
                "current_length": 0,
                "max_length": max_seq_len,
            }

        self.active_caches[sequence_id] = {
            "cache": cache_entry,
            "memory_mb": total_memory_mb,
            "last_accessed": time.time(),
        }

        self.memory_usage += total_memory_mb
        return cache_entry

    def update_cache_tpu_optimized(
        self,
        sequence_id: str,
        layer_idx: int,
        new_keys: jnp.ndarray,
        new_values: jnp.ndarray,
    ) -> Dict[str, jnp.ndarray]:
        """TPU-optimized cache update with minimal memory copies."""

        if sequence_id not in self.active_caches:
            raise ValueError(f"Cache not found: {sequence_id}")

        cache_entry = self.active_caches[sequence_id]["cache"][layer_idx]
        current_len = cache_entry["current_length"]
        new_len = current_len + new_keys.shape[0]

        if new_len > cache_entry["max_length"]:
            raise ValueError("Cache overflow - implement sliding window")

        # Efficient in-place update using JAX array updates
        updated_keys = cache_entry["key"].at[current_len:new_len].set(new_keys)
        updated_values = cache_entry["value"].at[current_len:new_len].set(new_values)

        # Update cache entry
        cache_entry["key"] = updated_keys
        cache_entry["value"] = updated_values
        cache_entry["current_length"] = new_len

        self.active_caches[sequence_id]["last_accessed"] = time.time()

        return {
            "key": updated_keys[:new_len],
            "value": updated_values[:new_len],
        }

    def get_cache_optimized(self, sequence_id: str, layer_idx: int) -> Dict[str, jnp.ndarray]:
        """Get cache with TPU-optimized memory layout."""

        if sequence_id not in self.active_caches:
            return {"key": None, "value": None}

        cache_entry = self.active_caches[sequence_id]["cache"][layer_idx]
        current_len = cache_entry["current_length"]

        if current_len == 0:
            return {"key": None, "value": None}

        # Return only the used portion
        return {
            "key": cache_entry["key"][:current_len],
            "value": cache_entry["value"][:current_len],
        }
```

## TPU-Optimized Inference Pipeline

### Custom TPU Engine

```python
from jax_inference_engine.core.engine import InferenceEngine
import jax
import jax.numpy as jnp

class TPUInferenceEngine(InferenceEngine):
    """TPU-optimized inference engine with custom sharding and memory management."""

    def __init__(self, config: EngineConfig):
        # Initialize distributed JAX if multi-host
        if config.hardware.num_devices > 8:
            if not hasattr(jax, '_jax_distributed_initialized'):
                jax.distributed.initialize()
                jax._jax_distributed_initialized = True

        super().__init__(config)

        # Setup TPU-specific components
        self.sharding_manager = TPUShardingManager(config)
        self.tpu_cache_manager = TPUKVCacheManager(
            config.optimization,
            config.hardware
        )

        # Compile inference functions for TPU
        self._compile_tpu_functions()

    def _compile_tpu_functions(self):
        """Compile inference functions with TPU-specific optimizations."""

        # Compile generation step
        @jax.jit
        def tpu_generate_step(
            input_ids: jnp.ndarray,
            past_key_values: Optional[Dict],
            temperature: float,
            top_p: float,
            top_k: int,
        ):
            return self._generate_step_impl(
                input_ids, past_key_values, temperature, top_p, top_k
            )

        # Compile batch inference
        @jax.jit
        def tpu_batch_inference(input_batch: jnp.ndarray):
            return jax.vmap(self.model)(input_batch)

        self._tpu_generate_step = tpu_generate_step
        self._tpu_batch_inference = tpu_batch_inference

        print("TPU inference functions compiled successfully")

    def generate_tpu_optimized(
        self,
        prompt: str,
        max_tokens: int = 100,
        **kwargs
    ):
        """TPU-optimized generation with proper sharding."""

        # Tokenize and shard input
        input_ids = self.tokenizer.encode(prompt)
        input_array = jnp.array([input_ids])

        # Shard input across data parallel dimension
        sharded_input = jax.device_put(
            input_array,
            sharding.NamedSharding(
                self.sharding_manager.mesh,
                sharding.PartitionSpec('data', None)
            )
        )

        # Generate with proper memory management
        generated_tokens = []
        past_kv = None

        for step in range(max_tokens):
            # Run generation step
            outputs = self._tpu_generate_step(
                sharded_input,
                past_kv,
                kwargs.get('temperature', 0.8),
                kwargs.get('top_p', 0.9),
                kwargs.get('top_k', 40),
            )

            next_token = outputs['next_token']
            past_kv = outputs['past_key_values']

            generated_tokens.append(int(next_token[0]))

            # Check for EOS
            if generated_tokens[-1] == self.config.model.eos_token_id:
                break

            # Prepare next input
            sharded_input = jax.device_put(
                jnp.array([[next_token[0]]]),
                sharding.NamedSharding(
                    self.sharding_manager.mesh,
                    sharding.PartitionSpec('data', None)
                )
            )

        # Decode result
        full_tokens = input_ids + generated_tokens
        generated_text = self.tokenizer.decode(full_tokens)
        return generated_text[len(prompt):]

    def benchmark_tpu(self, num_runs: int = 10):
        """TPU-specific benchmarking."""

        prompts = [
            "The future of artificial intelligence",
            "In a world where technology",
            "The key to successful machine learning",
        ]

        results = []

        for run in range(num_runs):
            start_time = time.time()

            # Batch generation
            batch_results = []
            for prompt in prompts:
                result = self.generate_tpu_optimized(
                    prompt,
                    max_tokens=50,
                    temperature=0.0,  # Deterministic
                )
                batch_results.append(result)

            end_time = time.time()
            run_time = end_time - start_time

            tokens_generated = sum(len(self.tokenizer.encode(r)) for r in batch_results)
            tokens_per_second = tokens_generated / run_time

            results.append({
                'run': run + 1,
                'time': run_time,
                'tokens': tokens_generated,
                'tps': tokens_per_second,
            })

            print(f"Run {run + 1}: {tokens_per_second:.1f} tok/s")

        # Calculate statistics
        avg_tps = sum(r['tps'] for r in results) / len(results)
        max_tps = max(r['tps'] for r in results)
        min_tps = min(r['tps'] for r in results)

        print(f"\nTPU Benchmark Results:")
        print(f"Average TPS: {avg_tps:.1f}")
        print(f"Max TPS: {max_tps:.1f}")
        print(f"Min TPS: {min_tps:.1f}")

        return {
            'average_tps': avg_tps,
            'max_tps': max_tps,
            'min_tps': min_tps,
            'runs': results,
        }
```

## Production Serving Setup

### TPU Serving Configuration

```python
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import asyncio
import uvicorn

class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: int = 100
    temperature: float = 0.8
    top_p: float = 0.9
    top_k: int = 40

class TPUInferenceServer:
    """Production TPU inference server."""

    def __init__(self, model_path: str, config_override: Optional[Dict] = None):
        # Create TPU-optimized configuration
        self.config = create_tpu_config("llama-7b", "auto")

        if config_override:
            for key, value in config_override.items():
                setattr(self.config, key, value)

        # Initialize engine
        self.engine = TPUInferenceEngine(self.config)
        self.engine.load_model(model_path)
        self.engine.load_tokenizer(model_path)

        # Warm up
        print("Warming up TPU inference engine...")
        self.engine.warmup()
        print("TPU server ready!")

    async def generate(self, request: GenerateRequest):
        """Async generation endpoint."""
        try:
            # Run inference in thread pool to avoid blocking
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(
                None,
                self.engine.generate_tpu_optimized,
                request.prompt,
                request.max_tokens,
                {"temperature": request.temperature, "top_p": request.top_p, "top_k": request.top_k}
            )

            return {
                "generated_text": result,
                "prompt": request.prompt,
            }

        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

# Create FastAPI app
app = FastAPI(title="TPU Inference Server")
server = None

@app.on_event("startup")
async def startup():
    global server
    server = TPUInferenceServer("/path/to/model")

@app.post("/generate")
async def generate(request: GenerateRequest):
    return await server.generate(request)

@app.get("/health")
async def health():
    return {"status": "healthy", "devices": len(jax.devices())}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
```

### Deployment Script

Create `deploy_tpu_server.py`:

```python
#!/usr/bin/env python3
"""Deploy TPU inference server."""

import os
import sys
import subprocess
from pathlib import Path

def deploy_tpu_server(
    model_path: str,
    tpu_name: str,
    zone: str,
    project: str,
    port: int = 8000
):
    """Deploy inference server to TPU VM."""

    # Copy server code to TPU
    print("Copying server code to TPU...")
    subprocess.run([
        "gcloud", "compute", "tpus", "tpu-vm", "scp",
        "tpu_inference_server.py",
        f"{tpu_name}:",
        f"--zone={zone}",
        f"--project={project}"
    ])

    # Install dependencies and start server
    start_command = f"""
        cd /home/$(whoami) &&
        pip install fastapi uvicorn &&
        python3 tpu_inference_server.py --model-path {model_path} --port {port}
    """

    print(f"Starting server on TPU {tpu_name}...")
    subprocess.run([
        "gcloud", "compute", "tpus", "tpu-vm", "ssh",
        tpu_name,
        f"--zone={zone}",
        f"--project={project}",
        f"--command={start_command}"
    ])

if __name__ == "__main__":
    if len(sys.argv) < 5:
        print("Usage: deploy_tpu_server.py <model_path> <tpu_name> <zone> <project>")
        sys.exit(1)

    deploy_tpu_server(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4])
```

## Performance Monitoring

### TPU Utilization Monitoring

```python
import jax
import time
from collections import deque

class TPUMonitor:
    """Monitor TPU performance and utilization."""

    def __init__(self, window_size: int = 100):
        self.window_size = window_size
        self.metrics = {
            'tps_history': deque(maxlen=window_size),
            'latency_history': deque(maxlen=window_size),
            'memory_usage': deque(maxlen=window_size),
        }

    def record_inference(self, tokens_generated: int, inference_time: float):
        """Record inference metrics."""
        tps = tokens_generated / inference_time if inference_time > 0 else 0
        self.metrics['tps_history'].append(tps)
        self.metrics['latency_history'].append(inference_time)

    def get_current_stats(self):
        """Get current performance statistics."""
        if not self.metrics['tps_history']:
            return {}

        return {
            'avg_tps': sum(self.metrics['tps_history']) / len(self.metrics['tps_history']),
            'avg_latency': sum(self.metrics['latency_history']) / len(self.metrics['latency_history']),
            'max_tps': max(self.metrics['tps_history']),
            'min_tps': min(self.metrics['tps_history']),
            'device_count': jax.device_count(),
            'process_count': jax.process_count() if hasattr(jax, 'process_count') else 1,
        }

    def print_stats(self):
        """Print current statistics."""
        stats = self.get_current_stats()
        if stats:
            print(f"TPU Performance Stats:")
            print(f"  Avg TPS: {stats['avg_tps']:.1f}")
            print(f"  Avg Latency: {stats['avg_latency']:.3f}s")
            print(f"  Max TPS: {stats['max_tps']:.1f}")
            print(f"  Devices: {stats['device_count']}")

# Usage
monitor = TPUMonitor()

# During inference
start_time = time.time()
result = engine.generate("test prompt", max_tokens=50)
end_time = time.time()

tokens_generated = len(engine.tokenizer.encode(result.text))
monitor.record_inference(tokens_generated, end_time - start_time)
monitor.print_stats()
```

## Troubleshooting TPU Inference

### Common Issues and Solutions

```python
def diagnose_tpu_issues():
    """Diagnose common TPU inference issues."""

    print("TPU Diagnosis Report")
    print("=" * 40)

    # Check device availability
    devices = jax.devices()
    print(f"Available devices: {len(devices)}")

    tpu_devices = [d for d in devices if d.platform == 'tpu']
    print(f"TPU devices: {len(tpu_devices)}")

    if not tpu_devices:
        print("❌ No TPU devices found")
        return

    # Test basic computation
    try:
        x = jnp.ones(1000)
        result = jnp.sum(x)
        print(f"✅ Basic computation works: {result}")
    except Exception as e:
        print(f"❌ Basic computation failed: {e}")

    # Test compilation
    try:
        @jax.jit
        def test_fn(x):
            return x * 2

        result = test_fn(jnp.array([1, 2, 3]))
        print(f"✅ JIT compilation works: {result}")
    except Exception as e:
        print(f"❌ JIT compilation failed: {e}")

    # Check memory
    try:
        # Test large array allocation
        large_array = jnp.ones((10000, 10000), dtype=jnp.bfloat16)
        print(f"✅ Large array allocation works: {large_array.shape}")
    except Exception as e:
        print(f"❌ Large array allocation failed: {e}")

    # Multi-host check
    if hasattr(jax, 'process_count'):
        print(f"Process count: {jax.process_count()}")
        print(f"Process index: {jax.process_index()}")

diagnose_tpu_issues()
```

## Next Steps

- **Production Deployment**: [Production Deployment Guide](TPU_PRODUCTION.md)
- **Scaling**: Learn about horizontal scaling across multiple TPU slices
- **Monitoring**: Set up comprehensive monitoring and alerting
- **Cost Optimization**: Implement preemptible instances and autoscaling