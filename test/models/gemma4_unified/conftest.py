# -*- coding: utf-8 -*-
"""gemma4_unified model-level test fixtures (official minimum test set,
section 16.3).

Design notes:
- The whole pytest session builds exactly one LLM engine (12B weights are
  ~24GB; this avoids same-process multi-engine memory-allocator risks, a
  measured lesson on the metax platform);
- Engine configuration = the official acceptance setup: static KV cache (this
  model does not support paged scheduling or batch>1).
- The model path is injected via GEMMA4_UNIFIED_MODEL_DIR; when absent all
  tests are skipped (the official requirements do not ask for uploaded
  weights).

See the _gemma4_unified_test_utils.py file header for the environment
variables.
"""

import logging
import os
import types

import _gemma4_unified_test_utils as utils
import pytest


class _CollectHandler(logging.Handler):
    """Collect infinilm logs (used by the no-CPU-fallback device/log
    assertions)."""

    def __init__(self):
        super().__init__()
        self.messages = []

    def emit(self, record):
        try:
            self.messages.append(record.getMessage())
        except Exception:  # noqa: BLE001  a record with broken formatting
            # must not fail the test
            pass


@pytest.fixture(scope="session")
def model_dir():
    return utils.model_dir_or_skip()


@pytest.fixture(scope="session")
def expected_device():
    return os.environ.get(utils.DEVICE_ENV, utils.DEFAULT_DEVICE)


@pytest.fixture(scope="session")
def gemma4_engine(model_dir, expected_device):
    """Session-scoped engine: the official 12B (or any gemma4_unified weight
    directory).

    Returns a state (SimpleNamespace):
      llm           the LLM instance
      log_messages  infinilm log text captured during engine init
      device        expected device (string, e.g. "metax")
      dtype         weight dtype (string)
      model_dir     model directory
    """
    if not utils.has_checkpoint_weights(model_dir):
        pytest.skip(
            f"no safetensors weights under {model_dir} (the official "
            f"requirements do not ask for uploaded weights); skipping "
            f"engine tests"
        )

    from infinilm.llm.llm import LLM

    dtype = os.environ.get(utils.DTYPE_ENV, utils.DEFAULT_DTYPE)
    max_cache_len = int(
        os.environ.get(utils.MAX_CACHE_LEN_ENV, utils.DEFAULT_MAX_CACHE_LEN)
    )

    handler = _CollectHandler()
    inf_logger = logging.getLogger("infinilm")
    inf_logger.addHandler(handler)
    inf_logger.setLevel(logging.INFO)

    llm = None
    try:
        llm = LLM(
            model_path=model_dir,
            device=expected_device,
            dtype=dtype,
            cache_type="static",
            max_cache_len=max_cache_len,
            static_cache_capacity=1,
            enable_prefix_caching=True,
        )
        state = types.SimpleNamespace(
            llm=llm,
            log_messages=handler.messages,
            device=expected_device,
            dtype=dtype,
            model_dir=model_dir,
        )
        yield state
    finally:
        if llm is not None:
            llm.close()
        inf_logger.removeHandler(handler)
