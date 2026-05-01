# src/models/base_wrapper.py
from abc import ABC, abstractmethod
from typing import Any
import torch


class BaseVLMWrapper(ABC):
    """Abstract wrapper ensuring consistent interface across VLMs."""

    @abstractmethod
    def load(self, model_path: str, device: str = "cuda") -> None:
        """Load model and tokenizer. Register forward hooks for gate extraction."""

    @abstractmethod
    def generate(self, image_path: str, prompt: str, max_new_tokens: int = 128) -> str:
        """Generate a caption. Gate weights captured as side-effect via hooks."""

    @abstractmethod
    def get_gate_weights(self) -> dict[str, torch.Tensor]:
        """
        Return gate weights from the most recent generate() call.
        Returns: {layer_name: Tensor shape (seq_len, num_experts)}
        """

    def clear_gate_cache(self) -> None:
        """Clear cached gate weights between generate() calls."""
        self._gate_cache = {}
