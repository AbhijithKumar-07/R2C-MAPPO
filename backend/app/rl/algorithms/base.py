"""
Abstract Base Class for Multi-Agent Reinforcement Learning Algorithms.
Standardizes action selection, training updates, and checkpoint persistence.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
from pathlib import Path
import torch


class BaseMARLAlgorithm(ABC):
    """Abstract base class for all MARL algorithms."""

    def __init__(self, name: str, device: torch.device = torch.device("cpu")):
        self.name = name
        self.device = device
        self.total_steps: int = 0
        self.total_episodes: int = 0

    @abstractmethod
    def select_actions(
        self,
        observations: Dict[str, Any],
        deterministic: bool = False
    ) -> Dict[str, Any]:
        """Selects actions given observations for all agents."""
        pass

    @abstractmethod
    def train_step(self, buffer: Any) -> Dict[str, float]:
        """Performs policy and value updates from experience buffer."""
        pass

    @abstractmethod
    def save_checkpoint(self, path: Path) -> None:
        """Saves model weights and training state to disk."""
        pass

    @abstractmethod
    def load_checkpoint(self, path: Path) -> None:
        """Loads model weights and training state from disk."""
        pass
