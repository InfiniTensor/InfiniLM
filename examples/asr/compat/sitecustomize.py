from transformers import AutoFeatureExtractor, PretrainedConfig


class FireConfig(PretrainedConfig):
    model_type = "fireredasr2"


_register = AutoFeatureExtractor.register


def register(config_class, feature_extractor_class, **kwargs):
    if config_class == "FireRedASR2FeatureExtractor":
        config_class = FireConfig
    return _register(config_class, feature_extractor_class, **kwargs)


AutoFeatureExtractor.register = staticmethod(register)
