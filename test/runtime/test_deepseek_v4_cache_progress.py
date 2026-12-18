from types import SimpleNamespace

import pytest
from infinilm._v4_profile import PROFILE
from infinilm.llm.llm import LLMEngine
from infinilm.llm.request import InferenceRequest, RequestStatus
from infinilm.llm.sampling_params import SamplingParams
from infinilm.llm.scheduler import Scheduler

pytestmark = pytest.mark.skipif(
    PROFILE not in ("dynamic_offset",),
    reason="Requires the deepseek v4 cache progress scheduler configuration",
)


@pytest.mark.parametrize("replay", (False, True))
def test_idle_prefill_reclaims_lower_priority_partial_kv(monkeypatch, replay):
    monkeypatch.setenv("INFINILM_DSV4_INCREMENTAL_KV", "1")
    scheduler = Scheduler(
        max_batch_size=2,
        num_blocks=13,
        block_size=32,
        max_num_batched_tokens=64,
        chunked_prefill_size=64,
        enable_prefix_caching=False,
        enable_deepseek_v4_cache=True,
    )
    requests = []
    for row in range(2):
        request = InferenceRequest(
            request_id=str(row),
            prompt_token_ids=[100 + row] * (768 if replay else 896),
            sampling_params=SamplingParams(max_tokens=300, ignore_eos=True),
        )
        if replay:
            for token in range(129):
                request.append_generated_token_id(200 + row + token)
            request.kv_recompute_until = 896
        scheduler.add_request(request)
        assert scheduler.waiting_queue.sync_q.get_nowait() is request
        scheduler._claim_request(request)
        scheduler._decode_priority[request.request_id] = row
        # Six persistent ratio-4 pages per request consume the pool. Both
        # requests are on a page boundary and need another page to continue.
        for start in range(0, 768, 64):
            assert scheduler._allocate_deepseek_v4_slots(request, 64, start) is not None
            scheduler.commit_computed_tokens(request, start + 64)
        request.num_computed_tokens = 768
        request.chunked_prefill_pending = True
        request.status = RequestStatus.WAITING
        requests.append(request)
    for request in requests:
        scheduler.waiting_queue.sync_q.put_nowait(request)

    head, tail = requests
    expected_tail_tokens = list(tail.generated_token_ids)
    assert scheduler.ratio4_cache_manager.get_total_usable_blocks() == 0
    # First pass cannot advance either live prefix, so it may only reclaim.
    first = scheduler.schedule()
    if first is None:
        first = scheduler.schedule()
    assert first is not None, (
        "the scheduler made no progress with both prefixes blocked"
    )
    assert first.scheduled_requests == [head] and first.is_prefill
    assert not tail.block_table and not tail.ratio4_block_table
    assert tail.num_computed_tokens == 0
    assert tail.kv_recompute_until == (896 if replay else None)
    assert list(tail.generated_token_ids) == expected_tail_tokens

    consumer = SimpleNamespace(
        scheduler=scheduler,
        _validate_sampled_token_ids=LLMEngine._validate_sampled_token_ids,
    )
    LLMEngine._update_requests(consumer, [head], [999])
    assert head.num_computed_tokens == 832
    for request in requests:
        request.status = RequestStatus.FINISHED
        scheduler.complete_requests([request])
    assert scheduler.ratio4_cache_manager.get_total_usable_blocks() == 12


def test_window_pool_tracks_physical_pages_independently(monkeypatch):
    monkeypatch.setenv("INFINILM_DSV4_INCREMENTAL_KV", "1")
    monkeypatch.setenv("INFINILM_DSV4_STATE_BLOCKS", "16")
    monkeypatch.setenv("INFINILM_DSV4_STATE4_BLOCK_SIZE", "2")
    scheduler = Scheduler(
        max_batch_size=2,
        num_blocks=64,
        block_size=32,
        max_num_batched_tokens=64,
        chunked_prefill_size=64,
        enable_prefix_caching=False,
        enable_deepseek_v4_cache=True,
    )
    assert scheduler.ratio4_cache_manager.num_blocks == 64
    assert scheduler.state4_cache_manager.num_blocks == 256
    assert scheduler.state128_cache_manager.num_blocks == 64
    rows = [InferenceRequest(str(i), prompt_token_ids=[200] * 1024) for i in range(3)]
    for row in rows:
        scheduler.add_request(row)
        assert scheduler.waiting_queue.sync_q.get_nowait() is row
        scheduler._claim_request(row)
    for row in rows[:2]:
        assert scheduler.can_accept_request(row, 0)
        for end in range(64, 1025, 64):
            assert scheduler._allocate_deepseek_v4_slots(row, 64, end - 64) is not None
            scheduler.commit_computed_tokens(row, end)
        assert len(row.state4_block_table) == 512
        assert all(0 < page < 256 or page == -1 for page in row.state4_block_table)
        assert len(row.ratio4_block_table) == 8
        row.chunked_prefill_pending = True
    assert not scheduler.can_accept_request(rows[2], 0)
    rows[0].status = RequestStatus.FINISHED
    scheduler.complete_requests([rows[0]])
    assert scheduler.can_accept_request(rows[2], 0)
    for row in rows[1:]:
        row.status = RequestStatus.FINISHED
    scheduler.complete_requests(rows[1:])
    for manager, _ in scheduler._deepseek_v4_cache_groups():
        assert manager.get_total_usable_blocks() == manager.num_blocks - 1


@pytest.mark.parametrize("pages", [0, 8, 65])
def test_invalid_window_capacity_is_rejected(monkeypatch, pages):
    monkeypatch.setenv("INFINILM_DSV4_STATE_BLOCKS", str(pages))
    with pytest.raises(ValueError, match="state pool"):
        Scheduler(
            max_batch_size=2,
            num_blocks=64,
            block_size=32,
            max_num_batched_tokens=64,
            chunked_prefill_size=64,
            enable_prefix_caching=False,
            enable_deepseek_v4_cache=True,
        )


@pytest.mark.parametrize("block_size,window", [(2, 8), (8, 128), (32, 128)])
def test_window_decode_matches_single_token_allocation(block_size, window):
    from infinilm.llm.deepseek_v4_cache_manager import SlidingWindowBlockManager

    def create():
        return SlidingWindowBlockManager(
            32, block_size, window, reserve_null_block=True
        )

    actual, reference = create(), create()
    table, expected = [], []
    for length in range(1, 1026):
        expected, slots = reference.allocate_slots(1, length - 1, expected)
        previous = table
        table, slot = actual.append_slot(table, length)
        assert table is previous
        assert [slot] == slots and table == expected
        assert actual.used_block_ids == reference.used_block_ids
        actual.recycle_before(length, table)
        reference.recycle_before(length, expected)
        assert table == expected


@pytest.mark.parametrize("windowed", (False, True))
def test_verify_publication_is_private_and_conflicts_are_atomic(windowed):
    from infinilm.llm.cache_manager import BlockManager
    from infinilm.llm.deepseek_v4_cache_manager import SlidingWindowBlockManager

    pool = SlidingWindowBlockManager(8, 4, 12) if windowed else BlockManager(8, 4)
    table, _ = pool.allocate_slots(5)
    before = pool.get_total_usable_blocks()
    with pytest.raises(RuntimeError, match="another row"):
        pool.truncate_blocks_many([table, table[1:]], [4, 1])
    with pytest.raises(RuntimeError, match="overlap"):
        pool.truncate_blocks_many([table, table], [4, 4])
    assert pool.get_total_usable_blocks() == before
    (snapshot,) = pool.truncate_blocks_many([table], [5])
    (kept,) = pool.truncate_blocks_many([table], [4])
    assert pool.get_total_usable_blocks() == before + 1
    assert snapshot == table and kept == table[:1]
    table.clear()
    assert len(snapshot) == 2 and kept == snapshot[:1]


def test_sliding_verify_single_slot_across_page_boundary():
    from infinilm.llm.deepseek_v4_cache_manager import SlidingWindowBlockManager

    pool = SlidingWindowBlockManager(8, 4, 12)
    table, _ = pool.allocate_slots(3)
    before = pool.get_total_usable_blocks()
    same, slots = pool.append_slots(table, 4, 1)
    assert same is table and slots == [table[0] * 4 + 3]
    assert pool.get_total_usable_blocks() == before
    same, slots = pool.append_slots(table, 5, 1)
    assert same is table and slots == [table[1] * 4]
    assert pool.get_total_usable_blocks() == before - 1
    pool.truncate_blocks_many([table], [4])
    assert pool.get_total_usable_blocks() == before


def test_decode_table_reuse_tracks_recycled_pages():
    from copy import deepcopy

    from infinilm.llm.scheduler import SchedulerOutput
    from infinilm.processors.basic_llm_processor import BasicLLMProcessor

    processor = BasicLLMProcessor.__new__(BasicLLMProcessor)
    # Simulate the host tensor copy without requiring an initialized device.
    processor._tensor_from_list = lambda data, dtype: deepcopy(data)
    req = InferenceRequest(
        "reuse", prompt_token_ids=[5] * 32, sampling_params=SamplingParams(max_tokens=4)
    )
    req.append_generated_token_id(7)
    req.num_local_cached_tokens = 32
    req.slot_mapping = [96]
    req.block_table = [2, 3]
    req.ratio4_block_table = [1]
    req.ratio128_block_table = [1]
    req.state4_block_table = [-1, -1, -1, 4, 5]
    req.state128_block_table = [6, 7]
    batch = SchedulerOutput([req])
    first = processor.build_model_inputs(batch)
    second = processor.build_model_inputs(batch)
    assert second["block_tables"] is first["block_tables"]
    req.block_table[0] = -1
    req.state4_block_table[-1] = 8
    third = processor.build_model_inputs(batch)
    assert third["block_tables"] == [[-1, 3]]
    assert first["block_tables"] == [[2, 3]]
    assert third["state4_block_tables"][0][-1] == 8
    assert third["ratio4_block_tables"] is first["ratio4_block_tables"]


def test_decode_reuses_active_pages_until_next_boundary(monkeypatch):
    monkeypatch.setenv("INFINILM_DSV4_INCREMENTAL_KV", "1")
    monkeypatch.setenv("INFINILM_DSV4_STATE4_BLOCK_SIZE", "8")
    scheduler = Scheduler(
        max_batch_size=1,
        num_blocks=64,
        block_size=32,
        max_num_batched_tokens=64,
        chunked_prefill_size=64,
        enable_prefix_caching=False,
        enable_deepseek_v4_cache=True,
        decode_lookahead_tokens=0,
    )
    req = InferenceRequest(
        "decode",
        prompt_token_ids=[5] * 31,
        sampling_params=SamplingParams(max_tokens=4),
    )
    scheduler.add_request(req)
    assert scheduler.waiting_queue.sync_q.get_nowait() is req
    scheduler._claim_request(req)
    scheduler._decode_priority[req.request_id] = 0
    assert scheduler._allocate_deepseek_v4_slots(req, 31, 0) is not None
    scheduler.commit_computed_tokens(req, 31)
    req.num_computed_tokens = 31
    req.status = RequestStatus.RUNNING
    for length in (32, 33):
        req.append_generated_token_id(7)
        scheduler.running_queue.sync_q.put_nowait(req)
        batch = []
        scheduler._schedule_v4_incremental_decode(batch, set(), 1)
        assert batch == [req]
        assert req.num_local_cached_tokens == length - 1
        assert req.num_blocks == (length + 31) // 32
        assert req.slot_mapping == [req.block_table[-1] * 32 + (length - 1) % 32]
        assert len(req.state4_block_table) == (length + 7) // 8
        scheduler.commit_computed_tokens(req, length)


def test_window_cache_reports_live_pages_to_scheduler_stats(monkeypatch):
    from infinilm.llm import scheduler_stats
    from infinilm.llm.deepseek_v4_cache_manager import SlidingWindowBlockManager

    monkeypatch.setattr(scheduler_stats, "LOG_INTERVAL", 0)
    cache = SlidingWindowBlockManager(8, 32, 128)
    stats = scheduler_stats.SchedulerStats(prefix_caching_enabled=False)
    table, _ = cache.allocate_slots(33)
    stats.record_prefill(33)
    stats.maybe_log(1, 0, cache)
    assert sum(cache.blocks[i].ref_count > 0 for i in cache.used_block_ids) == 2
    cache.free_blocks(table)
    assert not cache.used_block_ids
