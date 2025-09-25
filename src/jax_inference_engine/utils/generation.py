"""Generation utilities and sampling functions."""

import jax
import jax.numpy as jnp
from typing import Tuple, Optional
from dataclasses import dataclass
import chex


@dataclass
class GenerationConfig:
    """Configuration for text generation."""
    max_tokens: int = 256
    temperature: float = 0.8
    top_p: float = 0.9
    top_k: int = 40
    do_sample: bool = True
    num_beams: int = 1
    repetition_penalty: float = 1.0
    length_penalty: float = 1.0
    early_stopping: bool = True
    pad_token_id: Optional[int] = None
    eos_token_id: Optional[int] = None
    bos_token_id: Optional[int] = None


class GenerationUtils:
    """Utilities for text generation and sampling."""

    def __init__(self, seed: int = 42):
        self.rng_key = jax.random.PRNGKey(seed)

    def sample_next_token(
        self,
        logits: jnp.ndarray,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int = 0,
        do_sample: bool = True,
        repetition_penalty: float = 1.0,
        previous_tokens: Optional[jnp.ndarray] = None,
    ) -> Tuple[jnp.ndarray, Optional[jnp.ndarray]]:
        """Sample next token from logits with various sampling strategies."""

        batch_size = logits.shape[0] if logits.ndim > 1 else 1
        if logits.ndim == 1:
            logits = logits[None, :]  # Add batch dimension

        # Apply repetition penalty
        if repetition_penalty != 1.0 and previous_tokens is not None:
            logits = self._apply_repetition_penalty(logits, previous_tokens, repetition_penalty)

        if not do_sample or temperature == 0.0:
            # Greedy sampling
            next_tokens = jnp.argmax(logits, axis=-1)
            logprobs = jax.nn.log_softmax(logits, axis=-1)
            token_logprobs = jnp.take_along_axis(logprobs, next_tokens[..., None], axis=-1).squeeze(-1)
            return next_tokens, token_logprobs

        # Temperature scaling
        if temperature != 1.0:
            logits = logits / temperature

        # Top-k filtering
        if top_k > 0:
            logits = self._top_k_filtering(logits, top_k)

        # Top-p (nucleus) filtering
        if top_p < 1.0:
            logits = self._top_p_filtering(logits, top_p)

        # Sample from the filtered distribution
        self.rng_key, sample_key = jax.random.split(self.rng_key)
        probs = jax.nn.softmax(logits, axis=-1)
        next_tokens = jax.random.categorical(sample_key, logits, axis=-1)

        # Calculate log probabilities
        logprobs = jax.nn.log_softmax(logits, axis=-1)
        token_logprobs = jnp.take_along_axis(logprobs, next_tokens[..., None], axis=-1).squeeze(-1)

        return next_tokens, token_logprobs

    def _apply_repetition_penalty(
        self,
        logits: jnp.ndarray,
        previous_tokens: jnp.ndarray,
        penalty: float,
    ) -> jnp.ndarray:
        """Apply repetition penalty to logits."""

        batch_size, vocab_size = logits.shape

        # For each batch item, apply penalty to tokens that appear in previous_tokens
        for i in range(batch_size):
            if i < previous_tokens.shape[0]:
                unique_tokens = jnp.unique(previous_tokens[i])
                # Apply penalty: divide by penalty if logit > 0, multiply by penalty if logit < 0
                for token in unique_tokens:
                    if token >= 0 and token < vocab_size:  # Valid token
                        current_logit = logits[i, token]
                        if current_logit > 0:
                            logits = logits.at[i, token].set(current_logit / penalty)
                        else:
                            logits = logits.at[i, token].set(current_logit * penalty)

        return logits

    def _top_k_filtering(self, logits: jnp.ndarray, top_k: int) -> jnp.ndarray:
        """Filter logits to keep only top-k tokens."""

        batch_size, vocab_size = logits.shape

        if top_k >= vocab_size:
            return logits

        # Get top-k values and indices
        top_k_values, top_k_indices = jax.lax.top_k(logits, top_k)

        # Create mask for top-k tokens
        min_top_k_value = top_k_values[:, -1:]  # Shape: (batch_size, 1)
        keep_mask = logits >= min_top_k_value

        # Set non-top-k logits to negative infinity
        filtered_logits = jnp.where(keep_mask, logits, -jnp.inf)

        return filtered_logits

    def _top_p_filtering(self, logits: jnp.ndarray, top_p: float) -> jnp.ndarray:
        """Filter logits using nucleus (top-p) sampling."""

        if top_p >= 1.0:
            return logits

        # Sort logits in descending order
        sorted_logits = jnp.sort(logits, axis=-1)[:, ::-1]  # Descending order
        sorted_indices = jnp.argsort(logits, axis=-1)[:, ::-1]

        # Calculate cumulative probabilities
        sorted_probs = jax.nn.softmax(sorted_logits, axis=-1)
        cumulative_probs = jnp.cumsum(sorted_probs, axis=-1)

        # Create mask for tokens within top-p
        # We want to keep tokens where cumsum <= top_p, but ensure at least one token
        mask = cumulative_probs <= top_p
        # Ensure at least the top token is kept
        mask = mask.at[:, 0].set(True)

        # Apply mask to sorted logits
        filtered_sorted_logits = jnp.where(mask, sorted_logits, -jnp.inf)

        # Scatter back to original order
        batch_indices = jnp.arange(logits.shape[0])[:, None]
        filtered_logits = jnp.full_like(logits, -jnp.inf)

        # This is a simplified version - in practice, you might need more sophisticated scattering
        for i in range(logits.shape[0]):
            for j in range(logits.shape[1]):
                if mask[i, j]:
                    original_idx = sorted_indices[i, j]
                    filtered_logits = filtered_logits.at[i, original_idx].set(sorted_logits[i, j])

        return filtered_logits

    def beam_search(
        self,
        model,
        input_ids: jnp.ndarray,
        max_length: int,
        num_beams: int = 5,
        length_penalty: float = 1.0,
        early_stopping: bool = True,
        eos_token_id: Optional[int] = None,
        pad_token_id: Optional[int] = None,
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """Beam search generation (simplified implementation)."""

        batch_size, seq_len = input_ids.shape
        vocab_size = model.config.vocab_size

        # Initialize beam search state
        beam_scores = jnp.zeros((batch_size, num_beams))
        beam_scores = beam_scores.at[:, 1:].set(-1e9)  # Only first beam is active initially

        beam_tokens = jnp.zeros((batch_size, num_beams, max_length), dtype=jnp.int32)
        beam_tokens = beam_tokens.at[:, :, :seq_len].set(input_ids[:, None, :])

        done = jnp.zeros((batch_size, num_beams), dtype=bool)

        for step in range(seq_len, max_length):
            # Get current sequences
            current_sequences = beam_tokens[:, :, :step]

            # Run model on all beams
            model_inputs = current_sequences.reshape(-1, step)
            outputs = model(input_ids=model_inputs, use_cache=False)
            logits = outputs["logits"][:, -1, :]  # Last token logits
            logits = logits.reshape(batch_size, num_beams, vocab_size)

            # Calculate log probabilities
            log_probs = jax.nn.log_softmax(logits, axis=-1)

            # Add beam scores
            next_scores = beam_scores[:, :, None] + log_probs
            next_scores = next_scores.reshape(batch_size, -1)  # Flatten beams and vocab

            # Get top 2*num_beams candidates
            next_scores, next_tokens = jax.lax.top_k(next_scores, 2 * num_beams)

            # Convert flat indices back to beam and token indices
            next_beam_indices = next_tokens // vocab_size
            next_tokens = next_tokens % vocab_size

            # Select top num_beams candidates
            # This is a simplified version - full beam search requires more careful handling
            beam_scores = next_scores[:, :num_beams]

            # Update sequences (simplified)
            for i in range(num_beams):
                beam_idx = next_beam_indices[:, i]
                token = next_tokens[:, i]

                # Copy from selected beam and append new token
                beam_tokens = beam_tokens.at[:, i, step].set(token)

            # Check for EOS tokens
            if eos_token_id is not None:
                is_eos = next_tokens[:, :num_beams] == eos_token_id
                done = done | is_eos

                if early_stopping and jnp.all(done):
                    break

        return beam_tokens, beam_scores

    def generate_with_constraints(
        self,
        model,
        input_ids: jnp.ndarray,
        max_length: int,
        forbidden_tokens: Optional[jnp.ndarray] = None,
        required_tokens: Optional[jnp.ndarray] = None,
        **kwargs
    ) -> jnp.ndarray:
        """Generate with token constraints."""

        # This is a placeholder for constraint-based generation
        # In practice, you would modify the logits to enforce constraints

        generated_tokens = []
        current_tokens = input_ids

        for step in range(max_length):
            outputs = model(input_ids=current_tokens, use_cache=False)
            logits = outputs["logits"][:, -1, :]

            # Apply constraints
            if forbidden_tokens is not None:
                logits = logits.at[:, forbidden_tokens].set(-jnp.inf)

            if required_tokens is not None:
                # Force selection from required tokens (simplified)
                mask = jnp.zeros_like(logits, dtype=bool)
                mask = mask.at[:, required_tokens].set(True)
                logits = jnp.where(mask, logits, -jnp.inf)

            # Sample next token
            next_token, _ = self.sample_next_token(logits, **kwargs)
            generated_tokens.append(next_token)

            # Update input for next iteration
            current_tokens = jnp.concatenate([current_tokens, next_token[:, None]], axis=1)

        return jnp.stack(generated_tokens, axis=1)


def create_causal_mask(seq_len: int, dtype: jnp.dtype = jnp.bool_) -> jnp.ndarray:
    """Create causal attention mask for generation."""
    return jnp.tril(jnp.ones((seq_len, seq_len), dtype=dtype))


def create_generation_mask(
    input_length: int,
    total_length: int,
    dtype: jnp.dtype = jnp.bool_
) -> jnp.ndarray:
    """Create attention mask for generation where only input tokens attend to each other initially."""
    mask = jnp.tril(jnp.ones((total_length, total_length), dtype=dtype))

    # For positions beyond input_length, they can attend to all previous positions
    # This is the standard causal mask

    return mask


def apply_length_penalty(scores: jnp.ndarray, length: int, penalty: float = 1.0) -> jnp.ndarray:
    """Apply length penalty to beam search scores."""
    if penalty == 1.0:
        return scores

    # Google's formula: ((5 + length) / (5 + 1)) ^ penalty
    length_penalty = jnp.power((5 + length) / (5 + 1), penalty)
    return scores / length_penalty