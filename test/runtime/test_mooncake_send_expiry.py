"""CPU-only regression tests for Mooncake producer send revocation.

An expired producer send must give up ownership of its KV blocks before the
scheduler is told to free them, and a late pull must never build transfer
addresses from those released blocks (InfiniTensor/InfiniLM#599).
"""

import asyncio
import dataclasses
import importlib.util
import pathlib
import sys
import time
import types
from unittest import mock

import msgspec

ROOT = pathlib.Path(__file__).resolve().parents[2]
WORKER_PATH = (
    ROOT / "python/infinilm/kv_connector/mooncake/mooncake_connector_worker.py"
)


@dataclasses.dataclass
class _StubPullReqMeta:
    d_req_id: str
    local_block_ids: list
    pull_tasks_count: int = 0


def _module(name, **attrs):
    module = types.ModuleType(name)
    module.__path__ = []
    for key, value in attrs.items():
        setattr(module, key, value)
    return module


def _load_worker():
    connector = _module(
        "infinilm.kv_connector.mooncake.mooncake_connector",
        MooncakeConnectorMetadata=type("MooncakeConnectorMetadata", (), {}),
        PullReqMeta=_StubPullReqMeta,
    )
    utils = _module(
        "infinilm.kv_connector.mooncake.mooncake_utils",
        **{
            name: (lambda *args, **kwargs: None)
            for name in (
                "MooncakeBootstrapServer",
                "RegisterWorkerPayload",
                "get_ip",
                "get_mooncake_bootstrap_addr",
                "make_zmq_path",
                "make_zmq_socket",
                "should_launch_bootstrap_server",
            )
        },
    )
    stubs = {
        "infinilm": _module("infinilm"),
        "infinilm._core": _module("infinilm._core", Tensor=object, bfloat16=object()),
        "infinilm.kv_connector": _module("infinilm.kv_connector"),
        "infinilm.kv_connector.mooncake": _module("infinilm.kv_connector.mooncake"),
        connector.__name__: connector,
        utils.__name__: utils,
        "mooncake": _module("mooncake"),
        "mooncake.engine": _module("mooncake.engine", TransferEngine=object),
    }
    stubs["infinilm"]._core = stubs["infinilm._core"]
    name = "infinilm.kv_connector.mooncake.mooncake_connector_worker"
    spec = importlib.util.spec_from_file_location(name, WORKER_PATH)
    module = importlib.util.module_from_spec(spec)
    stubs[name] = module
    with mock.patch.dict(sys.modules, stubs):
        spec.loader.exec_module(module)
    return module


worker_module = _load_worker()
MooncakeConnectorWorker = worker_module.MooncakeConnectorWorker
MooncakeXferMetadata = worker_module.MooncakeXferMetadata
MooncakeXferResponse = worker_module.MooncakeXferResponse
MooncakeXferResponseStatus = worker_module.MooncakeXferResponseStatus
MooncakeXferReqStatus = worker_module.MooncakeXferReqStatus
SendBlockMeta = worker_module.SendBlockMeta
_decoder = msgspec.msgpack.Decoder(MooncakeXferResponse)


class _Engine:
    def __init__(self):
        self.calls = []

    def batch_transfer_sync_write(self, session, src, dst, lengths):
        self.calls.append((session, list(src), list(dst), list(lengths)))
        return 0


class _Sock:
    def __init__(self):
        self.sent = []

    async def send_multipart(self, parts):
        self.sent.append(parts)


def _producer():
    worker = object.__new__(MooncakeConnectorWorker)
    worker.async_zmq_ctx = types.SimpleNamespace(term=lambda: None)
    worker.is_kv_consumer = True
    worker.is_kv_producer = True
    worker.tp_rank = 0
    worker.reqs_need_send = {}
    worker._revoked_send_transfers = {}
    worker.finished_sending_reqs = set()
    worker.kv_caches_base_addr = [1000, 2000]
    worker.block_len = 64
    worker.engine = _Engine()
    worker._sender_executor = None
    worker._encoder = msgspec.msgpack.Encoder()
    return worker


def _send_meta(p_req_id, transfer_id, local_block_ids, expire_time):
    send_meta = SendBlockMeta(
        p_req_id=p_req_id,
        transfer_id=transfer_id,
        local_block_ids=local_block_ids,
        ready=asyncio.Event(),
        expire_time=expire_time,
    )
    send_meta.ready.set()
    return send_meta


def _pull_meta(req_blocks):
    return MooncakeXferMetadata(
        remote_hostname="consumer-host",
        remote_port=12345,
        remote_tp_size=1,
        remote_tp_rank=0,
        req_blocks=req_blocks,
        kv_caches_base_addr=[5000, 6000],
        kv_flag_addr=[],
    )


def _responses(sock):
    return [_decoder.decode(parts[1]) for parts in sock.sent]


async def _pull(worker, req_blocks):
    worker.sender_loop = asyncio.get_running_loop()
    sock = _Sock()
    # A missing reply must not stall the test for the production timeout.
    await asyncio.wait_for(
        worker.send_kv_to_decode(b"consumer", sock, _pull_meta(req_blocks)),
        timeout=5,
    )
    return _responses(sock)


def test_expired_send_is_revoked_when_reported_to_scheduler():
    worker = _producer()
    worker.reqs_need_send["xfer-1"] = _send_meta(
        "p-1", "xfer-1", [3], time.perf_counter() - 1
    )

    worker.reqs_need_send["xfer-1"].sending = 1
    assert asyncio.run(worker.fetch_finished_sending_reqs()) == set()
    worker.reqs_need_send["xfer-1"].sending = 0
    assert asyncio.run(worker.fetch_finished_sending_reqs()) == {"p-1"}
    # The scheduler will now free these blocks, so the send entry must be gone
    # and later address construction must be refused.
    assert "xfer-1" not in worker.reqs_need_send
    assert "xfer-1" in worker._revoked_send_transfers
    # Check again beyond the original 480-second retry interval.
    with mock.patch.object(worker_module, "time") as clock:
        clock.perf_counter.return_value = time.perf_counter() + 481
        assert asyncio.run(worker.fetch_finished_sending_reqs()) == set()


def test_late_pull_after_expiry_fails_without_touching_released_blocks():
    worker = _producer()
    worker.reqs_need_send["xfer-1"] = _send_meta(
        "p-1", "xfer-1", [3], time.perf_counter() - 1
    )
    assert asyncio.run(worker.fetch_finished_sending_reqs()) == {"p-1"}

    with mock.patch.object(
        worker, "_build_transfer_params", wraps=worker._build_transfer_params
    ) as build:
        responses = asyncio.run(_pull(worker, {"d-1": ("xfer-1", [0])}))
        assert worker.engine.calls == []
        build.assert_not_called()
    assert len(responses) == 1
    assert responses[0].status == MooncakeXferResponseStatus.FINISH
    assert responses[0].reqs_ids == ["d-1"]
    assert responses[0].reqs_statues == [MooncakeXferReqStatus.XFER_FAIL]
    assert "revoked" in responses[0].msg.lower()


def test_live_pull_still_transfers_from_the_producer_blocks():
    worker = _producer()
    worker.reqs_need_send["xfer-1"] = _send_meta(
        "p-1", "xfer-1", [3], time.perf_counter() + 60
    )
    responses = asyncio.run(_pull(worker, {"d-1": ("xfer-1", [0])}))
    assert worker.engine.calls == [
        ("consumer-host:12345", [1192, 2192], [5000, 6000], [64, 64])
    ]
    assert len(responses) == 1
    assert responses[0].status == MooncakeXferResponseStatus.FINISH
    assert responses[0].reqs_statues == [MooncakeXferReqStatus.SUCCESS]
    assert worker.reqs_need_send == {}
    assert worker.finished_sending_reqs == {"p-1"}


def test_pull_reports_revoked_and_live_transfers_separately():
    worker = _producer()
    worker.reqs_need_send["xfer-live"] = _send_meta(
        "p-live", "xfer-live", [2], time.perf_counter() + 60
    )
    worker.reqs_need_send["xfer-dead"] = _send_meta(
        "p-dead", "xfer-dead", [3], time.perf_counter() - 1
    )
    assert asyncio.run(worker.fetch_finished_sending_reqs()) == {"p-dead"}
    responses = asyncio.run(
        _pull(
            worker,
            {"d-dead": ("xfer-dead", [0]), "d-live": ("xfer-live", [4])},
        )
    )
    assert [response.status for response in responses] == [
        MooncakeXferResponseStatus.CONTINUE,
        MooncakeXferResponseStatus.FINISH,
    ]
    assert responses[0].reqs_ids == ["d-dead"]
    assert responses[0].reqs_statues == [MooncakeXferReqStatus.XFER_FAIL]
    assert responses[1].reqs_ids == ["d-live"]
    assert responses[1].reqs_statues == [MooncakeXferReqStatus.SUCCESS]
    assert worker.engine.calls == [
        ("consumer-host:12345", [1128, 2128], [5256, 6256], [64, 64])
    ]
    assert worker.finished_sending_reqs == {"p-live"}


def test_revoked_transfer_is_not_resurrected_by_late_metadata():
    worker = _producer()
    worker.reqs_need_send["xfer-1"] = _send_meta(
        "p-1", "xfer-1", [3], time.perf_counter() - 1
    )
    assert asyncio.run(worker.fetch_finished_sending_reqs()) == {"p-1"}
    metadata = types.SimpleNamespace(
        reqs_to_send={
            "p-1": ("xfer-1", []),
            "p-2": ("xfer-live", []),
        },
        reqs_not_processed=set(),
    )
    asyncio.run(worker.record_send_reqs(metadata))
    assert "xfer-1" not in worker.reqs_need_send
    assert "xfer-live" in worker.reqs_need_send
    metadata.reqs_to_send = {"p-1": ("xfer-1", [3])}
    metadata.reqs_not_processed = {"xfer-1"}
    asyncio.run(worker.record_send_reqs(metadata))
    assert "xfer-1" not in worker.reqs_need_send
    assert "xfer-live" in worker.reqs_need_send


def test_receiver_treats_revoked_reply_as_a_failed_receive():
    worker = object.__new__(MooncakeConnectorWorker)
    worker.async_zmq_ctx = types.SimpleNamespace(term=lambda: None)
    worker.is_kv_consumer = True
    worker.is_kv_producer = True
    worker.timeout_reqs_to_recv = {}
    worker.xfer_failed_recving_reqs_ids = set()
    response = MooncakeXferResponse(
        status=MooncakeXferResponseStatus.FINISH,
        reqs_ids=["d-1"],
        reqs_statues=[MooncakeXferReqStatus.XFER_FAIL],
        msg="Transfer revoked: the producer released its KV blocks.",
    )

    count, finished, success_block_ids = worker.process_pulling_result(
        "producer", response, {"d-1": _StubPullReqMeta("d-1", [0])}
    )

    assert count == 1
    assert finished == {"d-1"}
    assert success_block_ids == []
    assert worker.xfer_failed_recving_reqs_ids == {"d-1"}


def test_tombstone_expires_after_retention_window():
    worker = _producer()
    worker.reqs_need_send["xfer-old"] = _send_meta("p-old", "xfer-old", [1], 99)
    with mock.patch.object(worker_module, "time") as clock:
        clock.perf_counter.return_value = 100
        assert asyncio.run(worker.fetch_finished_sending_reqs()) == {"p-old"}
        worker.reqs_need_send["xfer-recent"] = _send_meta(
            "p-recent", "xfer-recent", [2], 998
        )
        clock.perf_counter.return_value = 999
        assert asyncio.run(worker.fetch_finished_sending_reqs()) == {"p-recent"}
        assert set(worker._revoked_send_transfers) == {"xfer-old", "xfer-recent"}
        clock.perf_counter.return_value = 1000
        assert asyncio.run(worker.fetch_finished_sending_reqs()) == set()
        assert set(worker._revoked_send_transfers) == {"xfer-recent"}

    # Once the tombstone is gone the id behaves like an unknown transfer
    # again: a fresh send for it can be recorded without being ignored.
    allocated = types.SimpleNamespace(
        reqs_to_send={"p-new": ("xfer-old", [])}, reqs_not_processed=set()
    )
    asyncio.run(worker.record_send_reqs(allocated))
    assert worker.reqs_need_send["xfer-old"].p_req_id == "p-new"
    finished = types.SimpleNamespace(
        reqs_to_send={"p-new": ("xfer-old", [1])}, reqs_not_processed=set()
    )
    asyncio.run(worker.record_send_reqs(finished))
    assert worker.reqs_need_send["xfer-old"].local_block_ids == [1]
