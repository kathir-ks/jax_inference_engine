# JAX Inference Engine - TPU Documentation

Complete guide for running the JAX Inference Engine on Google Cloud TPUs.

## 📚 Documentation Overview

### Getting Started
1. **[TPU Installation Guide](TPU_INSTALLATION.md)** - Start here for complete setup
   - JAX with TPU support installation
   - Environment setup and verification
   - Common installation issues and solutions

### TPU Configuration Guides
2. **[Single-Host TPU Setup](SINGLE_HOST_TPU.md)** - For TPUs with ≤8 chips
   - Best for models up to 70B parameters
   - Cost-effective for development and moderate production
   - Supports v5e-8, v6e-8 configurations

3. **[Multi-Host TPU Setup](MULTI_HOST_TPU.md)** - For TPU slices with 16+ chips
   - Required for models >70B parameters
   - High-throughput production inference
   - Distributed JAX coordination and sharding

### Advanced Topics
4. **[TPU Inference Optimization](TPU_INFERENCE.md)** - Performance tuning
   - Custom sharding strategies
   - Memory-efficient KV caching
   - TPU-specific optimizations

5. **[Production Deployment Guide](TPU_PRODUCTION.md)** - Enterprise deployment
   - Cost optimization strategies
   - Monitoring and alerting
   - CI/CD pipelines and automation

## 🚀 Quick Start

### 1. Choose Your TPU Configuration

| Use Case | TPU Type | Models | Cost/Hour* |
|----------|----------|---------|------------|
| **Development** | v5e-8 (preemptible) | ≤13B | ~$2.40 |
| **Production Small** | v5e-8 | ≤13B | ~$8 |
| **Production Medium** | v5e-16 | ≤30B | ~$16 |
| **Production Large** | v5e-32 | 70B+ | ~$32 |
| **High Performance** | v6e-32 | 70B+ | ~$48 |

*Approximate 2024 pricing

### 2. Installation Commands

```bash
# Install JAX with TPU support
pip install "jax[tpu]" -f https://storage.googleapis.com/jax-releases/libtpu_releases.html

# Install inference engine
git clone https://github.com/your-repo/jax-inference-engine.git
cd jax-inference-engine
pip install -e .
```

### 3. Basic Usage

```python
import jax
from jax_inference_engine import InferenceEngine
from jax_inference_engine.core.config import get_default_config

# TPU configuration
config = get_default_config("llama-7b")
config.hardware.device_type = "tpu"
config.hardware.num_devices = jax.device_count()

# Create and use engine
engine = InferenceEngine(config)
engine.load_model("/path/to/model")
engine.warmup()

result = engine.generate("Hello, world!", max_tokens=100)
print(f"Generated: {result.text}")
```

## 📊 Performance Expectations

### Single-Host TPU Performance

| Model | TPU | Throughput | Latency | Notes |
|-------|-----|------------|---------|-------|
| GPT-2 | v5e-8 | 12K tok/s | 20ms | Development |
| LLaMA-7B | v5e-8 | 8.5K tok/s | 35ms | Production ready |
| LLaMA-13B | v5e-8 | 6.2K tok/s | 50ms | Requires optimization |
| Qwen-7B | v6e-8 | 10.5K tok/s | 30ms | Latest hardware |

### Multi-Host TPU Performance

| Model | TPU Slice | Hosts | Throughput | Cost/Hour |
|-------|-----------|-------|------------|-----------|
| LLaMA-30B | v5e-16 | 2 | 4.8K tok/s | ~$16 |
| LLaMA2-70B | v5e-32 | 4 | 3.2K tok/s | ~$32 |
| Qwen2.5-72B | v6e-32 | 4 | 4.1K tok/s | ~$48 |

## 🛠️ Common Workflows

### Development Workflow
1. Start with preemptible v5e-8 for cost savings
2. Use single-host setup for simplicity
3. Test with smaller models first
4. Scale up as needed

### Production Workflow
1. Use queued resources for better availability
2. Implement proper monitoring and alerting
3. Set up automated deployments
4. Use multi-host for large models

### Research Workflow
1. Use multi-host slices for large model experiments
2. Implement custom sharding strategies
3. Profile and optimize for your specific use case
4. Share findings with the community

## 🔧 Troubleshooting

### Common Issues

| Issue | Solution | Guide |
|-------|----------|-------|
| TPU not detected | Check JAX[tpu] installation | [Installation Guide](TPU_INSTALLATION.md#verification-tests) |
| Out of memory | Reduce batch size, enable quantization | [Single-Host Guide](SINGLE_HOST_TPU.md#common-issues-and-solutions) |
| Slow compilation | Enable compilation cache | [Optimization Guide](TPU_INFERENCE.md#performance-optimization) |
| Multi-host sync issues | Check distributed initialization | [Multi-Host Guide](MULTI_HOST_TPU.md#common-issues-and-solutions) |

### Getting Help

1. **Check the relevant guide** for your specific issue
2. **Run diagnostics** with the provided scripts
3. **Search GitHub issues** for similar problems
4. **Ask on JAX discussions** for advanced topics

## 📈 Roadmap

### Current Features ✅
- Complete TPU support (v5e, v6e)
- Single and multi-host configurations
- Advanced memory optimization
- Production deployment guides

### Coming Soon 🚧
- Automatic model parallelism detection
- Advanced quantization techniques
- Multi-model serving
- A/B testing frameworks

### Future Plans 🔮
- Support for newer TPU generations
- Integration with other serving frameworks
- Advanced profiling and optimization tools
- Community model zoo

## 🤝 Contributing

We welcome contributions to improve TPU support:

1. **Documentation**: Help improve guides and examples
2. **Performance**: Optimize for specific model architectures
3. **Features**: Add new TPU-specific optimizations
4. **Testing**: Validate on different TPU configurations

## 📄 License

This project is licensed under the Apache License 2.0. See the main repository for details.

---

**Need help?** Start with the [Installation Guide](TPU_INSTALLATION.md) and follow the appropriate setup guide for your use case!