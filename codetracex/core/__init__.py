"""Core utilities, hardware detection, exceptions, and logging for CodeTraceX."""

from codetracex.core.exceptions import (
    CodeTraceXError,
    ConfigurationError,
    ModelProviderError,
    OllamaConnectionError,
    ModelNotFoundError,
    EmbeddingError,
    EmbeddingDimensionMismatchError,
    HardwareDetectionError,
)
from codetracex.core.logger import logger, console, setup_logger
from codetracex.core.hardware import (
    GPUInfo,
    HardwareProfile,
    detect_hardware,
)

__all__ = [
    "CodeTraceXError",
    "ConfigurationError",
    "ModelProviderError",
    "OllamaConnectionError",
    "ModelNotFoundError",
    "EmbeddingError",
    "EmbeddingDimensionMismatchError",
    "HardwareDetectionError",
    "logger",
    "console",
    "setup_logger",
    "GPUInfo",
    "HardwareProfile",
    "detect_hardware",
]
