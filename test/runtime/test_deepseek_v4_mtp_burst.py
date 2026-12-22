"""Hygon C8 may fill a bounded batch before the first verification step."""

import os
from unittest.mock import patch

import pytest
from infinilm._v4_profile import PROFILE
from infinilm.llm.scheduler import Scheduler

pytestmark = pytest.mark.skipif(
    PROFILE not in ("channel_int8", "packed_int4"),
    reason="Requires the deepseek v4 mtp burst scheduler configuration",
)


@pytest.mark.parametrize(
    "burst,mtp,c8,batch,expected",
    [
        ("0", True, "1", 16, 1),
        ("1", True, "1", 16, 8),
        ("16", True, "1", 16, 16),
        ("16", False, "1", 16, 1),
        ("16", True, "0", 16, 1),
        ("16", True, "1", 8, 1),
    ],
)
def test_mtp_burst_limit(burst, mtp, c8, batch, expected):
    with patch.dict(os.environ, IND03_BURST=burst, INFINILM_MTP_GRAPH_C8=c8):
        scheduler = Scheduler(
            max_batch_size=batch,
            num_blocks=512,
            block_size=256,
            max_num_batched_tokens=4096,
            enable_prefix_caching=False,
            enable_deepseek_v4_mtp=mtp,
        )
        assert scheduler._mtp_burst_limit == expected
