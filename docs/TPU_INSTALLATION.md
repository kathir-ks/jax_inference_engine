# JAX TPU Installation Guide

This guide covers installing JAX with TPU support for the JAX Inference Engine on Google Cloud TPUs.

## Prerequisites

- Google Cloud Project with TPU API enabled
- gcloud CLI installed and configured
- Python 3.10+ environment

## Quick Start

### 1. Enable Required APIs

```bash
gcloud services enable tpu.googleapis.com
gcloud services enable compute.googleapis.com
```

### 2. Install JAX with TPU Support

```bash
# Install JAX with TPU support
pip install "jax[tpu]" -f https://storage.googleapis.com/jax-releases/libtpu_releases.html

# Install our inference engine with TPU dependencies
pip install -e ".[tpu]"
```

### 3. Verify Installation

```python
import jax
print(f"JAX version: {jax.__version__}")
print(f"Available devices: {jax.devices()}")
print(f"Device count: {jax.device_count()}")
```

## Detailed Installation Steps

### Environment Setup

#### Option 1: Virtual Environment (Recommended)
```bash
python -m venv venv-tpu
source venv-tpu/bin/activate  # Linux/Mac
# venv-tpu\Scripts\activate  # Windows

pip install --upgrade pip
```

#### Option 2: Conda Environment
```bash
conda create -n jax-tpu python=3.11
conda activate jax-tpu
```

### JAX Installation Options

#### Standard Installation
```bash
pip install "jax[tpu]" -f https://storage.googleapis.com/jax-releases/libtpu_releases.html
```

#### Development/Nightly Build
```bash
pip install --upgrade "jax[tpu]" -f https://storage.googleapis.com/jax-releases/libtpu_releases.html
```

#### Specific JAX Version
```bash
pip install "jax[tpu]==0.4.25" -f https://storage.googleapis.com/jax-releases/libtpu_releases.html
```

### Additional Dependencies

```bash
# Core dependencies
pip install flax>=0.9.0 optax>=0.2.0 chex>=0.1.86

# Checkpoint handling
pip install orbax-checkpoint>=0.5.0

# Model loading from HuggingFace
pip install transformers>=4.40.0 torch --index-url https://download.pytorch.org/whl/cpu

# Tokenizers
pip install tokenizers>=0.19.0 sentencepiece>=0.2.0
```

## Verification Tests

### Basic Device Check
```python
import jax
import jax.numpy as jnp

# Check JAX installation
print(f"JAX version: {jax.__version__}")
print(f"JAX devices: {jax.devices()}")
print(f"JAX local devices: {jax.local_devices()}")

# Test basic computation
x = jnp.array([1, 2, 3, 4])
y = jnp.array([5, 6, 7, 8])
result = x + y
print(f"Simple computation result: {result}")
```

### TPU-Specific Tests
```python
# Check TPU availability
tpu_devices = [d for d in jax.devices() if d.platform == 'tpu']
print(f"TPU devices found: {len(tpu_devices)}")

if tpu_devices:
    print("TPU devices:")
    for i, device in enumerate(tpu_devices):
        print(f"  {i}: {device}")

    # Test TPU computation
    @jax.jit
    def tpu_test_fn(x):
        return jnp.sum(x ** 2)

    test_array = jnp.ones((1000,))
    result = tpu_test_fn(test_array)
    print(f"TPU computation result: {result}")
else:
    print("No TPU devices found - check your setup")
```

### JAX Inference Engine Test
```python
from jax_inference_engine.core.config import get_default_config
from jax_inference_engine import InferenceEngine

# Test engine creation
config = get_default_config("gpt2")
config.hardware.device_type = "tpu"

engine = InferenceEngine(config)
print("JAX Inference Engine created successfully!")
print(f"Engine device info: {engine.get_model_info()}")
```

## Common Installation Issues

### Issue 1: TPU Not Found
```bash
# Symptoms: jax.devices() shows only CPU
# Solution: Ensure you're on a TPU VM
gcloud compute tpus tpu-vm list --zone=your-zone
```

### Issue 2: Version Conflicts
```bash
# Clear existing installation
pip uninstall jax jaxlib flax -y

# Reinstall with explicit versions
pip install "jax[tpu]==0.4.25" "jaxlib==0.4.25" -f https://storage.googleapis.com/jax-releases/libtpu_releases.html
pip install "flax==0.9.0"
```

### Issue 3: Import Errors
```python
# Test imports individually
try:
    import jax
    print("✓ JAX imported successfully")
except ImportError as e:
    print(f"✗ JAX import failed: {e}")

try:
    import flax
    print("✓ Flax imported successfully")
except ImportError as e:
    print(f"✗ Flax import failed: {e}")
```

### Issue 4: TPU Initialization Errors
```python
# Reset JAX backend
import jax
jax.clear_caches()

# Force TPU initialization
devices = jax.devices('tpu')  # This may help with initialization
```

## Environment Variables

### Useful JAX Environment Variables
```bash
# Enable XLA optimizations
export XLA_FLAGS="--xla_tpu_enable_latency_hiding_scheduler=true --xla_tpu_enable_async_collective_fusion=true"

# Memory management
export TPU_ML_PLATFORM="true"
export TPU_LOAD_LIBRARY="0"

# Debugging
export JAX_LOG_LEVEL="INFO"
export XLA_FLAGS="$XLA_FLAGS --xla_dump_to=/tmp/xla_dumps"
```

### Performance Tuning
```bash
# For large models
export XLA_FLAGS="$XLA_FLAGS --xla_tpu_enable_data_parallel_all_reduce_opt=true"

# Memory optimization
export XLA_FLAGS="$XLA_FLAGS --xla_tpu_spmd_threshold_for_allgather_cse=10000"
```

## Installation Script

Create `install_tpu.sh`:

```bash
#!/bin/bash
set -e

echo "Installing JAX Inference Engine with TPU support..."

# Update package manager
pip install --upgrade pip

# Install JAX with TPU
echo "Installing JAX with TPU support..."
pip install "jax[tpu]" -f https://storage.googleapis.com/jax-releases/libtpu_releases.html

# Install core ML dependencies
echo "Installing ML dependencies..."
pip install flax>=0.9.0 optax>=0.2.0 chex>=0.1.86 orbax-checkpoint>=0.5.0

# Install model and tokenization dependencies
echo "Installing model dependencies..."
pip install transformers>=4.40.0 tokenizers>=0.19.0 sentencepiece>=0.2.0

# Install PyTorch CPU (for model loading)
echo "Installing PyTorch CPU..."
pip install torch --index-url https://download.pytorch.org/whl/cpu

# Install serving dependencies
echo "Installing serving dependencies..."
pip install fastapi>=0.111.0 uvicorn>=0.30.0 pydantic>=2.7.0

# Install JAX Inference Engine
echo "Installing JAX Inference Engine..."
pip install -e .

echo "Installation complete!"

# Verify installation
python -c "
import jax
print(f'JAX version: {jax.__version__}')
print(f'Devices: {jax.devices()}')
print('Installation verification successful!')
"
```

Make executable and run:
```bash
chmod +x install_tpu.sh
./install_tpu.sh
```

## Next Steps

After successful installation:

1. **Single-Host Setup**: See [Single-Host TPU Setup](SINGLE_HOST_TPU.md)
2. **Multi-Host Setup**: See [Multi-Host TPU Setup](MULTI_HOST_TPU.md)
3. **Inference Configuration**: See [TPU Inference Guide](TPU_INFERENCE.md)
4. **Production Deployment**: See [Production Deployment Guide](TPU_PRODUCTION.md)

## Troubleshooting Resources

- [JAX Installation Docs](https://jax.readthedocs.io/en/latest/installation.html)
- [Google Cloud TPU Docs](https://cloud.google.com/tpu/docs)
- [JAX GitHub Issues](https://github.com/jax-ml/jax/issues)
- [JAX Discussions](https://github.com/jax-ml/jax/discussions)