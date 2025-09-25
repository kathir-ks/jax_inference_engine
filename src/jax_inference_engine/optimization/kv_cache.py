"""KV Cache management system with memory optimization."""

import jax
import jax.numpy as jnp
from typing import Dict, Optional, Tuple, Any, List
from dataclasses import dataclass
import chex
from collections import defaultdict
import time

from jax_inference_engine.core.config import OptimizationConfig


@dataclass
class CacheStats:
    """Statistics for KV cache usage."""
    total_memory_mb: float = 0.0
    active_sequences: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    evictions: int = 0
    fragmentation_ratio: float = 0.0


class KVCacheEntry:
    """Single KV cache entry for a sequence."""

    def __init__(
        self,
        sequence_id: str,
        max_length: int,
        num_layers: int,
        num_heads: int,
        head_dim: int,
        dtype: jnp.dtype = jnp.bfloat16
    ):
        self.sequence_id = sequence_id
        self.max_length = max_length
        self.current_length = 0
        self.last_accessed = time.time()
        self.dtype = dtype

        # Initialize cache tensors
        cache_shape = (max_length, num_heads, head_dim)
        self.cache = {}

        for layer_idx in range(num_layers):
            self.cache[layer_idx] = {
                "key": jnp.zeros(cache_shape, dtype=dtype),
                "value": jnp.zeros(cache_shape, dtype=dtype),
            }

    def update(self, layer_idx: int, key: jnp.ndarray, value: jnp.ndarray) -> None:
        """Update cache for a specific layer."""
        seq_len = key.shape[0]

        if self.current_length + seq_len > self.max_length:
            # Handle cache overflow - for now, raise error
            # In production, might implement sliding window or other strategies
            raise ValueError(f"Cache overflow: {self.current_length + seq_len} > {self.max_length}")

        # Update cache
        start_idx = self.current_length
        end_idx = self.current_length + seq_len

        self.cache[layer_idx]["key"] = self.cache[layer_idx]["key"].at[start_idx:end_idx].set(key)
        self.cache[layer_idx]["value"] = self.cache[layer_idx]["value"].at[start_idx:end_idx].set(value)

        self.current_length = end_idx
        self.last_accessed = time.time()

    def get(self, layer_idx: int) -> Dict[str, jnp.ndarray]:
        """Get cache for a specific layer."""
        self.last_accessed = time.time()

        if self.current_length == 0:
            return {"key": None, "value": None}

        return {
            "key": self.cache[layer_idx]["key"][:self.current_length],
            "value": self.cache[layer_idx]["value"][:self.current_length],
        }

    def get_memory_usage(self) -> float:
        """Get memory usage in MB."""
        total_elements = 0
        for layer_cache in self.cache.values():
            total_elements += layer_cache["key"].size + layer_cache["value"].size

        # Each element uses dtype.itemsize bytes
        total_bytes = total_elements * self.dtype.itemsize
        return total_bytes / (1024 * 1024)  # Convert to MB

    def reset(self) -> None:
        """Reset cache to empty state."""
        self.current_length = 0
        # Note: We don't actually zero out the arrays for performance
        # The current_length tracking handles logical reset


class KVCacheManager:
    """Advanced KV Cache manager with memory optimization and eviction policies."""

    def __init__(self, config: OptimizationConfig):
        self.config = config
        self.max_memory_gb = config.max_kv_cache_size_gb
        self.cache_dtype = getattr(jnp, config.kv_cache_dtype)

        # Cache storage
        self.caches: Dict[str, KVCacheEntry] = {}
        self.stats = CacheStats()

        # Memory management
        self.total_allocated_memory_mb = 0.0
        self.memory_threshold_mb = self.max_memory_gb * 1024  # Convert to MB

        print(f"KV Cache Manager initialized with max memory: {self.max_memory_gb:.1f} GB")

    def get_or_create_cache(
        self,
        sequence_id: str,
        max_length: int,
        num_layers: int,
        num_heads: int,
        head_dim: int,
    ) -> KVCacheEntry:
        """Get existing cache or create new one."""

        if sequence_id in self.caches:
            self.stats.cache_hits += 1
            return self.caches[sequence_id]

        self.stats.cache_misses += 1

        # Check memory limits before creating
        estimated_memory = self._estimate_cache_memory(
            max_length, num_layers, num_heads, head_dim, self.cache_dtype
        )

        if self.total_allocated_memory_mb + estimated_memory > self.memory_threshold_mb:
            self._evict_lru_caches(estimated_memory)

        # Create new cache
        cache_entry = KVCacheEntry(
            sequence_id=sequence_id,
            max_length=max_length,
            num_layers=num_layers,
            num_heads=num_heads,
            head_dim=head_dim,
            dtype=self.cache_dtype,
        )

        self.caches[sequence_id] = cache_entry
        self.total_allocated_memory_mb += estimated_memory
        self.stats.active_sequences += 1

        return cache_entry

    def update_cache(
        self,
        sequence_id: str,
        layer_idx: int,
        key: jnp.ndarray,
        value: jnp.ndarray,
    ) -> None:
        """Update KV cache for a specific sequence and layer."""

        if sequence_id not in self.caches:
            raise ValueError(f"Cache not found for sequence: {sequence_id}")

        cache_entry = self.caches[sequence_id]

        # Quantize if enabled
        if self.config.enable_kv_quantization:
            key, value = self._quantize_kv(key, value)

        cache_entry.update(layer_idx, key, value)

    def get_cache(self, sequence_id: str, layer_idx: int) -> Dict[str, Optional[jnp.ndarray]]:
        """Get KV cache for a specific sequence and layer."""

        if sequence_id not in self.caches:
            return {"key": None, "value": None}

        cache_entry = self.caches[sequence_id]
        cached_kv = cache_entry.get(layer_idx)

        # Dequantize if quantization was used
        if self.config.enable_kv_quantization and cached_kv["key"] is not None:
            cached_kv = self._dequantize_kv(cached_kv)

        return cached_kv

    def remove_cache(self, sequence_id: str) -> None:
        """Remove cache for a specific sequence."""

        if sequence_id in self.caches:
            cache_entry = self.caches[sequence_id]
            memory_freed = cache_entry.get_memory_usage()

            del self.caches[sequence_id]
            self.total_allocated_memory_mb -= memory_freed
            self.stats.active_sequences -= 1

    def _evict_lru_caches(self, required_memory_mb: float) -> None:
        """Evict least recently used caches to free memory."""

        if not self.caches:
            raise RuntimeError("No caches to evict but memory limit exceeded")

        # Sort by last accessed time
        sorted_caches = sorted(
            self.caches.items(),
            key=lambda x: x[1].last_accessed
        )

        freed_memory = 0.0
        caches_to_remove = []

        for sequence_id, cache_entry in sorted_caches:
            cache_memory = cache_entry.get_memory_usage()
            caches_to_remove.append(sequence_id)
            freed_memory += cache_memory

            self.stats.evictions += 1

            if freed_memory >= required_memory_mb:
                break

        # Remove selected caches
        for sequence_id in caches_to_remove:
            self.remove_cache(sequence_id)

        print(f"Evicted {len(caches_to_remove)} caches, freed {freed_memory:.1f} MB")

    def _estimate_cache_memory(
        self,
        max_length: int,
        num_layers: int,
        num_heads: int,
        head_dim: int,
        dtype: jnp.dtype,
    ) -> float:
        """Estimate memory usage for a cache entry."""

        # Each layer has key and value tensors
        elements_per_layer = 2 * max_length * num_heads * head_dim
        total_elements = elements_per_layer * num_layers

        # Memory in bytes
        bytes_per_element = dtype.itemsize
        total_bytes = total_elements * bytes_per_element

        # Convert to MB
        return total_bytes / (1024 * 1024)

    def _quantize_kv(
        self,
        key: jnp.ndarray,
        value: jnp.ndarray,
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """Quantize key and value tensors."""

        if self.config.kv_quantization_bits == 8:
            # Simple 8-bit quantization
            key = self._quantize_to_int8(key)
            value = self._quantize_to_int8(value)
        elif self.config.kv_quantization_bits == 4:
            # 4-bit quantization (more complex, simplified here)
            key = self._quantize_to_int4(key)
            value = self._quantize_to_int4(value)

        return key, value

    def _dequantize_kv(self, cached_kv: Dict[str, jnp.ndarray]) -> Dict[str, jnp.ndarray]:
        """Dequantize key and value tensors."""

        if self.config.kv_quantization_bits == 8:
            key = self._dequantize_from_int8(cached_kv["key"])
            value = self._dequantize_from_int8(cached_kv["value"])
        elif self.config.kv_quantization_bits == 4:
            key = self._dequantize_from_int4(cached_kv["key"])
            value = self._dequantize_from_int4(cached_kv["value"])
        else:
            key, value = cached_kv["key"], cached_kv["value"]

        return {"key": key, "value": value}

    def _quantize_to_int8(self, tensor: jnp.ndarray) -> jnp.ndarray:
        """Quantize tensor to int8."""
        # Simple symmetric quantization
        scale = jnp.max(jnp.abs(tensor)) / 127.0
        quantized = jnp.round(tensor / scale).astype(jnp.int8)

        # Store scale for dequantization (simplified - in practice, store separately)
        return quantized

    def _dequantize_from_int8(self, tensor: jnp.ndarray) -> jnp.ndarray:
        """Dequantize tensor from int8."""
        # This is simplified - in practice, need to store and retrieve scale
        scale = 1.0 / 127.0  # Placeholder
        return tensor.astype(self.cache_dtype) * scale

    def _quantize_to_int4(self, tensor: jnp.ndarray) -> jnp.ndarray:
        """Quantize tensor to int4 (simplified)."""
        # This is a placeholder - real int4 quantization is more complex
        scale = jnp.max(jnp.abs(tensor)) / 7.0
        quantized = jnp.clip(jnp.round(tensor / scale), -8, 7).astype(jnp.int8)
        return quantized

    def _dequantize_from_int4(self, tensor: jnp.ndarray) -> jnp.ndarray:
        """Dequantize tensor from int4 (simplified)."""
        scale = 1.0 / 7.0  # Placeholder
        return tensor.astype(self.cache_dtype) * scale

    def get_stats(self) -> CacheStats:
        """Get current cache statistics."""
        self.stats.total_memory_mb = self.total_allocated_memory_mb
        self.stats.active_sequences = len(self.caches)

        if self.stats.cache_hits + self.stats.cache_misses > 0:
            hit_rate = self.stats.cache_hits / (self.stats.cache_hits + self.stats.cache_misses)
        else:
            hit_rate = 0.0

        self.stats.fragmentation_ratio = self._calculate_fragmentation()

        return self.stats

    def _calculate_fragmentation(self) -> float:
        """Calculate cache fragmentation ratio."""
        if not self.caches:
            return 0.0

        total_allocated = 0.0
        total_used = 0.0

        for cache_entry in self.caches.values():
            allocated = cache_entry.get_memory_usage()
            used_ratio = cache_entry.current_length / cache_entry.max_length
            used = allocated * used_ratio

            total_allocated += allocated
            total_used += used

        if total_allocated == 0:
            return 0.0

        return 1.0 - (total_used / total_allocated)

    def clear_all_caches(self) -> None:
        """Clear all caches."""
        self.caches.clear()
        self.total_allocated_memory_mb = 0.0
        self.stats = CacheStats()

    def optimize_memory(self) -> None:
        """Run memory optimization routines."""
        # Compact fragmented caches, remove empty caches, etc.
        empty_caches = [
            seq_id for seq_id, cache in self.caches.items()
            if cache.current_length == 0
        ]

        for seq_id in empty_caches:
            self.remove_cache(seq_id)

        # Force garbage collection
        import gc
        gc.collect()

    def get_memory_info(self) -> Dict[str, Any]:
        """Get detailed memory information."""
        cache_details = {}

        for seq_id, cache_entry in self.caches.items():
            cache_details[seq_id] = {
                "memory_mb": cache_entry.get_memory_usage(),
                "current_length": cache_entry.current_length,
                "max_length": cache_entry.max_length,
                "utilization": cache_entry.current_length / cache_entry.max_length,
                "last_accessed": cache_entry.last_accessed,
            }

        return {
            "total_memory_mb": self.total_allocated_memory_mb,
            "memory_limit_mb": self.memory_threshold_mb,
            "memory_utilization": self.total_allocated_memory_mb / self.memory_threshold_mb,
            "num_active_caches": len(self.caches),
            "cache_details": cache_details,
            "stats": self.get_stats().__dict__,
        }