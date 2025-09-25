"""Main inference engine that orchestrates all components."""

import jax
import jax.numpy as jnp
from flax import nnx
from typing import Optional, Dict, Any, List, Union, Tuple, Generator
from dataclasses import dataclass
from pathlib import Path
import time

from jax_inference_engine.core.config import EngineConfig, ModelConfig
from jax_inference_engine.core.models import get_model_class
from jax_inference_engine.core.checkpoint import load_model_from_checkpoint
from jax_inference_engine.utils.tokenizer import TokenizerWrapper
from jax_inference_engine.optimization.kv_cache import KVCacheManager
from jax_inference_engine.utils.generation import GenerationUtils, GenerationConfig


@dataclass
class InferenceResult:
    """Result of inference operation."""
    text: str
    tokens: List[int]
    logprobs: Optional[List[float]] = None
    finish_reason: str = "length"
    generation_time: float = 0.0
    tokens_per_second: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0


@dataclass
class BatchInferenceResult:
    """Result of batch inference operation."""
    results: List[InferenceResult]
    total_time: float = 0.0
    average_tokens_per_second: float = 0.0


class InferenceEngine:
    """Main inference engine for JAX language models."""

    def __init__(
        self,
        config: EngineConfig,
        model: Optional[Any] = None,
        tokenizer: Optional[TokenizerWrapper] = None,
    ):
        self.config = config
        self._model = model
        self._tokenizer = tokenizer
        self._generation_utils = GenerationUtils()
        self._kv_cache_manager = KVCacheManager(config.optimization) if config.optimization.enable_kv_cache else None

        # JIT compile inference function for performance
        if config.optimization.enable_jit:
            self._jit_generate_step = jax.jit(self._generate_step, static_argnums=(2, 3, 4))
        else:
            self._jit_generate_step = self._generate_step

        # Device setup
        self._setup_devices()

    def _setup_devices(self) -> None:
        """Setup devices for inference."""
        available_devices = jax.devices()
        device_type = self.config.hardware.device_type

        if device_type == "tpu":
            self.devices = [d for d in available_devices if d.platform == "tpu"]
        elif device_type == "gpu":
            self.devices = [d for d in available_devices if d.platform == "gpu"]
        else:
            self.devices = [d for d in available_devices if d.platform == "cpu"]

        if not self.devices:
            # Fallback to any available device
            self.devices = available_devices[:self.config.hardware.num_devices]

        print(f"Using {len(self.devices)} {device_type} device(s): {self.devices}")

    @property
    def model(self) -> Any:
        """Get the loaded model."""
        if self._model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        return self._model

    @property
    def tokenizer(self) -> TokenizerWrapper:
        """Get the tokenizer."""
        if self._tokenizer is None:
            raise RuntimeError("Tokenizer not loaded. Call load_tokenizer() first.")
        return self._tokenizer

    def load_model(
        self,
        model_path: Optional[str] = None,
        checkpoint_format: str = "auto",
    ) -> None:
        """Load model from checkpoint."""
        if model_path is None:
            model_path = self.config.model.path

        if model_path is None:
            raise ValueError("model_path must be provided")

        print(f"Loading model from {model_path}")

        # Create RNG
        rngs = nnx.Rngs(42)  # Fixed seed for reproducible loading

        # Convert dtype strings to JAX dtypes
        dtype = getattr(jnp, self.config.model.dtype)
        param_dtype = getattr(jnp, self.config.model.param_dtype)

        # Load model
        self._model = load_model_from_checkpoint(
            model_path,
            config=self.config.model,
            checkpoint_format=checkpoint_format,
            rngs=rngs,
            dtype=dtype,
            param_dtype=param_dtype,
        )

        print(f"Model loaded successfully. Parameters: {self.model.get_num_params():,}")

    def load_tokenizer(self, tokenizer_path: Optional[str] = None) -> None:
        """Load tokenizer."""
        if tokenizer_path is None:
            tokenizer_path = self.config.model.path

        if tokenizer_path is None:
            raise ValueError("tokenizer_path must be provided")

        print(f"Loading tokenizer from {tokenizer_path}")
        self._tokenizer = TokenizerWrapper.from_pretrained(tokenizer_path)
        print("Tokenizer loaded successfully")

    @classmethod
    def from_pretrained(
        cls,
        model_path: str,
        config: Optional[EngineConfig] = None,
        checkpoint_format: str = "auto",
        **kwargs
    ) -> "InferenceEngine":
        """Create engine and load model from pretrained checkpoint."""

        if config is None:
            # Try to infer config from the model path
            from jax_inference_engine.core.config import get_default_config
            model_name = Path(model_path).name.lower()

            if "gpt" in model_name:
                config = get_default_config("gpt2")
            elif "llama" in model_name:
                config = get_default_config("llama-7b")
            elif "qwen" in model_name:
                config = get_default_config("qwen-7b")
            else:
                config = get_default_config("gpt2")

            # Update model path
            config.model.path = model_path

        # Override config with kwargs
        if kwargs:
            config_dict = config.to_dict()
            config_dict.update(kwargs)
            config = EngineConfig.from_dict(config_dict)

        # Create engine
        engine = cls(config)

        # Load model and tokenizer
        engine.load_model(model_path, checkpoint_format)
        engine.load_tokenizer(model_path)

        return engine

    def generate(
        self,
        prompt: Union[str, List[str]],
        max_tokens: Optional[int] = None,
        temperature: float = 0.8,
        top_p: float = 0.9,
        top_k: int = 40,
        do_sample: bool = True,
        pad_token_id: Optional[int] = None,
        eos_token_id: Optional[int] = None,
        return_logprobs: bool = False,
        **kwargs
    ) -> Union[InferenceResult, BatchInferenceResult]:
        """Generate text from prompt(s)."""

        start_time = time.time()

        # Handle batch vs single generation
        if isinstance(prompt, str):
            result = self._generate_single(
                prompt=prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                do_sample=do_sample,
                pad_token_id=pad_token_id,
                eos_token_id=eos_token_id,
                return_logprobs=return_logprobs,
                **kwargs
            )
            return result
        else:
            results = []
            for single_prompt in prompt:
                result = self._generate_single(
                    prompt=single_prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    do_sample=do_sample,
                    pad_token_id=pad_token_id,
                    eos_token_id=eos_token_id,
                    return_logprobs=return_logprobs,
                    **kwargs
                )
                results.append(result)

            total_time = time.time() - start_time
            avg_tps = sum(r.tokens_per_second for r in results) / len(results)

            return BatchInferenceResult(
                results=results,
                total_time=total_time,
                average_tokens_per_second=avg_tps
            )

    def _generate_single(
        self,
        prompt: str,
        max_tokens: Optional[int] = None,
        temperature: float = 0.8,
        top_p: float = 0.9,
        top_k: int = 40,
        do_sample: bool = True,
        pad_token_id: Optional[int] = None,
        eos_token_id: Optional[int] = None,
        return_logprobs: bool = False,
        **kwargs
    ) -> InferenceResult:
        """Generate text from single prompt."""

        start_time = time.time()

        # Use defaults from config
        if max_tokens is None:
            max_tokens = self.config.serving.default_max_tokens
        if pad_token_id is None:
            pad_token_id = self.config.model.pad_token_id
        if eos_token_id is None:
            eos_token_id = self.config.model.eos_token_id

        # Tokenize input
        input_tokens = self.tokenizer.encode(prompt)
        input_ids = jnp.array([input_tokens])  # Add batch dimension
        prompt_tokens = len(input_tokens)

        # Check input length
        if prompt_tokens > self.config.serving.max_prompt_length:
            raise ValueError(f"Prompt too long: {prompt_tokens} tokens (max: {self.config.serving.max_prompt_length})")

        # Initialize generation state
        past_key_values = None
        generated_tokens = []
        logprobs = [] if return_logprobs else None

        # Generation loop
        current_tokens = input_ids
        for step in range(max_tokens):
            # Generate next token
            outputs = self._jit_generate_step(
                current_tokens,
                past_key_values,
                temperature,
                top_p,
                top_k,
                do_sample,
            )

            next_token = outputs["next_token"]
            past_key_values = outputs["past_key_values"]

            if return_logprobs and "logprobs" in outputs:
                logprobs.append(float(outputs["logprobs"]))

            # Add to generated tokens
            generated_tokens.append(int(next_token[0]))  # Remove batch dimension

            # Check for EOS
            if eos_token_id is not None and generated_tokens[-1] == eos_token_id:
                break

            # Prepare next iteration
            current_tokens = jnp.array([[next_token[0]]])

        # Decode generated text
        all_tokens = input_tokens + generated_tokens
        full_text = self.tokenizer.decode(all_tokens)
        generated_text = full_text[len(prompt):]  # Remove prompt

        # Calculate metrics
        generation_time = time.time() - start_time
        completion_tokens = len(generated_tokens)
        tokens_per_second = completion_tokens / generation_time if generation_time > 0 else 0

        # Determine finish reason
        finish_reason = "stop" if (eos_token_id is not None and generated_tokens and generated_tokens[-1] == eos_token_id) else "length"

        return InferenceResult(
            text=generated_text,
            tokens=generated_tokens,
            logprobs=logprobs,
            finish_reason=finish_reason,
            generation_time=generation_time,
            tokens_per_second=tokens_per_second,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    def _generate_step(
        self,
        input_ids: jnp.ndarray,
        past_key_values: Optional[Dict[int, Dict[str, jnp.ndarray]]],
        temperature: float,
        top_p: float,
        top_k: int,
        do_sample: bool,
    ) -> Dict[str, Any]:
        """Single generation step."""

        # Forward pass
        outputs = self.model(
            input_ids=input_ids,
            past_key_values=past_key_values,
            use_cache=True,
            deterministic=not do_sample,
        )

        logits = outputs["logits"][:, -1, :]  # Get last token logits
        past_key_values = outputs["past_key_values"]

        # Apply sampling
        next_token, logprobs = self._generation_utils.sample_next_token(
            logits,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            do_sample=do_sample,
        )

        return {
            "next_token": next_token,
            "past_key_values": past_key_values,
            "logprobs": logprobs,
        }

    def stream_generate(
        self,
        prompt: str,
        **kwargs
    ) -> Generator[str, None, None]:
        """Stream generation token by token."""

        # This is a simplified streaming implementation
        # In practice, you might want more sophisticated streaming
        result = self.generate(prompt, **kwargs)

        if isinstance(result, InferenceResult):
            # Yield tokens progressively
            words = result.text.split()
            for i, word in enumerate(words):
                if i == 0:
                    yield word
                else:
                    yield " " + word
        else:
            raise ValueError("Streaming not supported for batch generation")

    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the loaded model."""
        if self._model is None:
            return {"status": "not_loaded"}

        memory_info = self.model.get_memory_usage()

        return {
            "status": "loaded",
            "architecture": self.model.get_architecture_name(),
            "config": self.config.model.to_dict(),
            "num_parameters": self.model.get_num_params(),
            "memory_usage_mb": memory_info["total_mb"],
            "devices": [str(d) for d in self.devices],
        }

    def warmup(self, prompt: str = "Hello, world!") -> None:
        """Warmup the model with a dummy generation."""
        print("Warming up model...")
        start_time = time.time()

        # Generate a short sequence to compile all functions
        _ = self.generate(
            prompt,
            max_tokens=10,
            temperature=0.0,  # Deterministic for consistent warmup
            do_sample=False,
        )

        warmup_time = time.time() - start_time
        print(f"Model warmed up in {warmup_time:.2f}s")

    def benchmark(
        self,
        prompt: str = "The quick brown fox jumps over the lazy dog.",
        max_tokens: int = 100,
        num_runs: int = 5,
    ) -> Dict[str, float]:
        """Benchmark the model performance."""
        print(f"Running benchmark with {num_runs} runs...")

        times = []
        token_counts = []

        for i in range(num_runs):
            result = self.generate(
                prompt,
                max_tokens=max_tokens,
                temperature=0.0,  # Deterministic
                do_sample=False,
            )

            if isinstance(result, InferenceResult):
                times.append(result.generation_time)
                token_counts.append(result.completion_tokens)

        avg_time = sum(times) / len(times)
        avg_tokens = sum(token_counts) / len(token_counts)
        avg_tps = avg_tokens / avg_time

        return {
            "average_generation_time": avg_time,
            "average_tokens_generated": avg_tokens,
            "average_tokens_per_second": avg_tps,
            "min_tokens_per_second": min(tc / t for tc, t in zip(token_counts, times)),
            "max_tokens_per_second": max(tc / t for tc, t in zip(token_counts, times)),
        }