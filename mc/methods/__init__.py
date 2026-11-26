"""Extension interfaces for memory consolidation methods."""

from ..data import ConsolidationInput
from .base import Method
from .prompt import PromptMethod
from .cortex import CortexMethod

__all__ = ["ConsolidationInput", "Method", "PromptMethod", "CortexMethod"]
