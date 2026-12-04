# -*- coding: utf-8 -*-
"""gemma4_unified 模型级测试夹具（官方最低测试集 §16.3）。

设计要点：
- 整个 pytest 会话只构建一个 LLM 引擎（12B 权重 ~24GB；避免同进程多引擎的
  显存分配器风险，metax 平台已有实测教训）；
- 引擎选型 = 官方验收同款：static KV cache（本模型不支持 paged 调度、batch=1）。
- 模型路径经 GEMMA4_UNIFIED_MODEL_DIR 注入；未提供时全部用例 skip
  （官方不要求上传模型权重）。

环境变量清单见 _gemma4_unified_test_utils.py 文件头。
"""

import logging
import os
import types

import pytest

import _gemma4_unified_test_utils as utils


class _CollectHandler(logging.Handler):
    """收集 infinilm 日志（用于"无 CPU fallback"的设备/日志断言）。"""

    def __init__(self):
        super().__init__()
        self.messages = []

    def emit(self, record):
        try:
            self.messages.append(record.getMessage())
        except Exception:  # noqa: BLE001  日志格式化失败的记录不影响测试
            pass


@pytest.fixture(scope="session")
def model_dir():
    return utils.model_dir_or_skip()


@pytest.fixture(scope="session")
def expected_device():
    return os.environ.get(utils.DEVICE_ENV, utils.DEFAULT_DEVICE)


@pytest.fixture(scope="session")
def gemma4_engine(model_dir, expected_device):
    """会话级引擎：官方 12B（或任何 gemma4_unified 权重目录）。

    返回 state（SimpleNamespace）：
      llm           LLM 实例
      log_messages  引擎初始化期间的 infinilm 日志文本
      device        期望设备（字符串，如 "metax"）
      dtype         权重 dtype（字符串）
      model_dir     模型目录
    """
    if not utils.has_checkpoint_weights(model_dir):
        pytest.skip(
            f"{model_dir} 下没有 safetensors 权重（官方不要求上传权重）；跳过引擎用例"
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
