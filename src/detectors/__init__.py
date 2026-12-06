"""Two-layer detection engines: deterministic regex/Presidio and local open-weight LLM."""

from src.detectors.deterministic import DeterministicDetector
from src.detectors.local_llm import (
    LocalLLMDetector,
    MockLocalLLMBackend,
    Transformers4BitBackend,
    VLLMBackend,
    ZDREgressGuard,
    ZDREgressViolationError,
)

__all__ = [
    "DeterministicDetector",
    "LocalLLMDetector",
    "MockLocalLLMBackend",
    "Transformers4BitBackend",
    "VLLMBackend",
    "ZDREgressGuard",
    "ZDREgressViolationError",
]
