"""Resolve the vLLM FireRed frontend before Transformers 5.14 scans mappings."""

from transformers import AutoFeatureExtractor
from transformers.processing_utils import transformers_module

_register = AutoFeatureExtractor.register


def register(config_class, feature_extractor_class, **kwargs):
    if config_class == "FireRedASR2FeatureExtractor":
        setattr(transformers_module, config_class, feature_extractor_class)
    return _register(config_class, feature_extractor_class, **kwargs)


AutoFeatureExtractor.register = staticmethod(register)
