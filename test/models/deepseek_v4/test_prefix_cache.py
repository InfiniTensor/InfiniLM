import json
from unittest.mock import patch

import pytest
from infinilm.config.engine_config import EngineConfig
from infinilm.llm.llm import LLMEngine


@pytest.mark.parametrize("cache_type", ["paged", "static"])
def test_prefix_cache_requires_independent_slots(tmp_path, cache_type):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "deepseek_v4"}))
    config = EngineConfig(model_path=str(tmp_path), cache_type=cache_type)

    with patch("infinilm.llm.llm.ModelRunner", side_effect=StopIteration) as runner:
        with pytest.raises(RuntimeError, match="--disable-prefix-caching"):
            LLMEngine(config)
        runner.assert_not_called()

        config.enable_prefix_caching = False
        with pytest.raises(StopIteration):
            LLMEngine(config)
        runner.assert_called_once_with(config)
