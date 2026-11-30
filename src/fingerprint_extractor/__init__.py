"""Fingerprint feature extraction library (global + local descriptors)."""

from .config import ExtractionConfig
from .models import FingerprintFeatures
from .pipeline import (
    extract_features,
    extract_features_dict,
    extract_features_from_array,
)

__version__ = "0.1.0"

__all__ = [
    "ExtractionConfig",
    "FingerprintFeatures",
    "__version__",
    "extract_features",
    "extract_features_dict",
    "extract_features_from_array",
]
