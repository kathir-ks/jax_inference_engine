"""Tokenizer wrapper for different tokenizer backends."""

import jax.numpy as jnp
from typing import List, Union, Optional, Dict, Any
from pathlib import Path
from abc import ABC, abstractmethod


class BaseTokenizer(ABC):
    """Base class for tokenizer implementations."""

    @abstractmethod
    def encode(self, text: str) -> List[int]:
        """Encode text to token IDs."""
        pass

    @abstractmethod
    def decode(self, token_ids: List[int]) -> str:
        """Decode token IDs to text."""
        pass

    @abstractmethod
    def get_vocab_size(self) -> int:
        """Get vocabulary size."""
        pass

    @property
    @abstractmethod
    def pad_token_id(self) -> Optional[int]:
        """Get pad token ID."""
        pass

    @property
    @abstractmethod
    def eos_token_id(self) -> Optional[int]:
        """Get EOS token ID."""
        pass

    @property
    @abstractmethod
    def bos_token_id(self) -> Optional[int]:
        """Get BOS token ID."""
        pass


class HuggingFaceTokenizer(BaseTokenizer):
    """HuggingFace tokenizer implementation."""

    def __init__(self, tokenizer_path: str):
        try:
            from transformers import AutoTokenizer
        except ImportError:
            raise ImportError("transformers is required for HuggingFace tokenizer")

        self.tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_path,
            trust_remote_code=True,
            use_fast=True,
        )

        # Ensure pad token is set
        if self.tokenizer.pad_token is None:
            if self.tokenizer.eos_token is not None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            else:
                self.tokenizer.add_special_tokens({'pad_token': '<pad>'})

    def encode(self, text: str) -> List[int]:
        """Encode text to token IDs."""
        return self.tokenizer.encode(text, add_special_tokens=False)

    def decode(self, token_ids: List[int]) -> str:
        """Decode token IDs to text."""
        return self.tokenizer.decode(token_ids, skip_special_tokens=False)

    def get_vocab_size(self) -> int:
        """Get vocabulary size."""
        return len(self.tokenizer.vocab)

    @property
    def pad_token_id(self) -> Optional[int]:
        """Get pad token ID."""
        return self.tokenizer.pad_token_id

    @property
    def eos_token_id(self) -> Optional[int]:
        """Get EOS token ID."""
        return self.tokenizer.eos_token_id

    @property
    def bos_token_id(self) -> Optional[int]:
        """Get BOS token ID."""
        return self.tokenizer.bos_token_id


class SentencePieceTokenizer(BaseTokenizer):
    """SentencePiece tokenizer implementation."""

    def __init__(self, model_path: str):
        try:
            import sentencepiece as spm
        except ImportError:
            raise ImportError("sentencepiece is required for SentencePiece tokenizer")

        self.sp = spm.SentencePieceProcessor(model_file=model_path)

        # Default special token IDs (may need adjustment based on model)
        self._bos_token_id = self.sp.bos_id() if self.sp.bos_id() != -1 else 1
        self._eos_token_id = self.sp.eos_id() if self.sp.eos_id() != -1 else 2
        self._pad_token_id = self.sp.pad_id() if self.sp.pad_id() != -1 else 0

    def encode(self, text: str) -> List[int]:
        """Encode text to token IDs."""
        return self.sp.encode(text, out_type=int)

    def decode(self, token_ids: List[int]) -> str:
        """Decode token IDs to text."""
        return self.sp.decode(token_ids)

    def get_vocab_size(self) -> int:
        """Get vocabulary size."""
        return self.sp.get_piece_size()

    @property
    def pad_token_id(self) -> Optional[int]:
        """Get pad token ID."""
        return self._pad_token_id

    @property
    def eos_token_id(self) -> Optional[int]:
        """Get EOS token ID."""
        return self._eos_token_id

    @property
    def bos_token_id(self) -> Optional[int]:
        """Get BOS token ID."""
        return self._bos_token_id


class TokenizersTokenizer(BaseTokenizer):
    """Tokenizers (HuggingFace tokenizers library) implementation."""

    def __init__(self, tokenizer_path: str):
        try:
            from tokenizers import Tokenizer
        except ImportError:
            raise ImportError("tokenizers is required for Tokenizers tokenizer")

        tokenizer_file = Path(tokenizer_path) / "tokenizer.json"
        if not tokenizer_file.exists():
            raise FileNotFoundError(f"tokenizer.json not found in {tokenizer_path}")

        self.tokenizer = Tokenizer.from_file(str(tokenizer_file))

        # Try to extract special token IDs
        self._pad_token_id = self._find_special_token_id("<pad>", 0)
        self._eos_token_id = self._find_special_token_id("</s>", 2)
        self._bos_token_id = self._find_special_token_id("<s>", 1)

    def _find_special_token_id(self, token: str, default: int) -> int:
        """Find special token ID or return default."""
        try:
            return self.tokenizer.token_to_id(token) or default
        except:
            return default

    def encode(self, text: str) -> List[int]:
        """Encode text to token IDs."""
        encoding = self.tokenizer.encode(text)
        return encoding.ids

    def decode(self, token_ids: List[int]) -> str:
        """Decode token IDs to text."""
        return self.tokenizer.decode(token_ids)

    def get_vocab_size(self) -> int:
        """Get vocabulary size."""
        return self.tokenizer.get_vocab_size()

    @property
    def pad_token_id(self) -> Optional[int]:
        """Get pad token ID."""
        return self._pad_token_id

    @property
    def eos_token_id(self) -> Optional[int]:
        """Get EOS token ID."""
        return self._eos_token_id

    @property
    def bos_token_id(self) -> Optional[int]:
        """Get BOS token ID."""
        return self._bos_token_id


class TokenizerWrapper:
    """Wrapper class that automatically detects and loads appropriate tokenizer."""

    def __init__(self, tokenizer: BaseTokenizer):
        self.tokenizer = tokenizer

    @classmethod
    def from_pretrained(cls, tokenizer_path: str) -> "TokenizerWrapper":
        """Load tokenizer from path, auto-detecting the format."""
        tokenizer_path = Path(tokenizer_path)

        # Try different tokenizer formats
        if (tokenizer_path / "tokenizer_config.json").exists():
            # HuggingFace format
            tokenizer = HuggingFaceTokenizer(str(tokenizer_path))
        elif (tokenizer_path / "tokenizer.json").exists():
            # Tokenizers format
            tokenizer = TokenizersTokenizer(str(tokenizer_path))
        elif tokenizer_path.suffix == ".model" or (tokenizer_path / "tokenizer.model").exists():
            # SentencePiece format
            model_path = str(tokenizer_path) if tokenizer_path.suffix == ".model" else str(tokenizer_path / "tokenizer.model")
            tokenizer = SentencePieceTokenizer(model_path)
        else:
            # Default to HuggingFace
            try:
                tokenizer = HuggingFaceTokenizer(str(tokenizer_path))
            except Exception as e:
                raise ValueError(f"Could not load tokenizer from {tokenizer_path}: {e}")

        return cls(tokenizer)

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        """Encode text to token IDs."""
        token_ids = self.tokenizer.encode(text)

        if add_bos and self.bos_token_id is not None:
            token_ids = [self.bos_token_id] + token_ids

        if add_eos and self.eos_token_id is not None:
            token_ids = token_ids + [self.eos_token_id]

        return token_ids

    def decode(self, token_ids: List[int], skip_special_tokens: bool = True) -> str:
        """Decode token IDs to text."""
        if skip_special_tokens:
            # Remove special tokens
            special_tokens = {self.pad_token_id, self.eos_token_id, self.bos_token_id}
            token_ids = [tid for tid in token_ids if tid not in special_tokens]

        return self.tokenizer.decode(token_ids)

    def batch_encode(
        self,
        texts: List[str],
        padding: bool = True,
        max_length: Optional[int] = None,
        truncation: bool = True,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> Dict[str, jnp.ndarray]:
        """Batch encode texts."""
        batch_token_ids = []

        for text in texts:
            token_ids = self.encode(text, add_bos=add_bos, add_eos=add_eos)

            # Truncate if necessary
            if truncation and max_length is not None:
                token_ids = token_ids[:max_length]

            batch_token_ids.append(token_ids)

        # Pad sequences if requested
        if padding:
            max_len = max_length or max(len(seq) for seq in batch_token_ids)
            pad_id = self.pad_token_id or 0

            padded_sequences = []
            attention_masks = []

            for seq in batch_token_ids:
                padding_length = max_len - len(seq)

                # Left padding (typically used for generation)
                padded_seq = [pad_id] * padding_length + seq
                attention_mask = [0] * padding_length + [1] * len(seq)

                padded_sequences.append(padded_seq)
                attention_masks.append(attention_mask)

            return {
                "input_ids": jnp.array(padded_sequences),
                "attention_mask": jnp.array(attention_masks),
            }
        else:
            # Return variable-length sequences
            return {
                "input_ids": batch_token_ids,
            }

    def batch_decode(
        self,
        batch_token_ids: Union[List[List[int]], jnp.ndarray],
        skip_special_tokens: bool = True,
    ) -> List[str]:
        """Batch decode token IDs to texts."""
        if isinstance(batch_token_ids, jnp.ndarray):
            batch_token_ids = batch_token_ids.tolist()

        return [
            self.decode(token_ids, skip_special_tokens=skip_special_tokens)
            for token_ids in batch_token_ids
        ]

    @property
    def vocab_size(self) -> int:
        """Get vocabulary size."""
        return self.tokenizer.get_vocab_size()

    @property
    def pad_token_id(self) -> Optional[int]:
        """Get pad token ID."""
        return self.tokenizer.pad_token_id

    @property
    def eos_token_id(self) -> Optional[int]:
        """Get EOS token ID."""
        return self.tokenizer.eos_token_id

    @property
    def bos_token_id(self) -> Optional[int]:
        """Get BOS token ID."""
        return self.tokenizer.bos_token_id

    def __len__(self) -> int:
        """Get vocabulary size."""
        return self.vocab_size