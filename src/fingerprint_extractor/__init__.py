"""Fingerprint feature extraction library (global + local descriptors)."""

from .clustering import ClusterModel, fit_clusters, predict_clusters
from .config import ExtractionConfig
from .models import FingerprintFeatures
from .pipeline import (
    extract_features,
    extract_features_dict,
    extract_features_from_array,
)

__version__ = "0.1.0"

__all__ = [
    "ClusterModel",
    "ExtractionConfig",
    "FingerprintFeatures",
    "__version__",
    "extract_features",
    "extract_features_dict",
    "extract_features_from_array",
    "fit_clusters",
    "predict_clusters",
]
