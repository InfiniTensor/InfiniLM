"""Launch one fresh interpreter per device. Only startup and supervision use Python."""

import logging
import os
import socket
import struct
import subprocess
import sys
import threading
import time
import weakref

logger = logging.getLogger(__name__)


def _terminate(workers):
    for worker in workers:
        if worker.poll() is None:
            worker.kill()


def _monitor(workers, sockets, stopping):
    while not stopping.wait(0.1):
        for rank, worker in enumerate(workers):
            code = worker.poll()
            if code is not None and not stopping.is_set():
                logger.error(
                    "V2 rank %d (pid=%d) exited unexpectedly: status=%d",
                    rank,
                    worker.pid,
                    code,
                )
                # Wake both submit and collect, even if a different rank
                # was the first peer in the coordinator's receive loop.
                for channel in sockets:
                    try:
                        channel.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                _terminate(workers)
                return


def _close(workers, sockets, stopping):
    stopping.set()
    for command in sockets[::2]:
        try:
            command.settimeout(1)
            command.sendall(struct.pack("=QQ", 8, 0))
        except OSError:
            pass
    deadline = time.monotonic() + 10
    try:
        for worker in workers:
            worker.wait(timeout=max(0, deadline - time.monotonic()))
    except subprocess.TimeoutExpired:
        _terminate(workers)
    finally:
        for rank, worker in enumerate(workers):
            status = worker.wait()
            if status:
                logger.error(
                    "V2 rank %d (pid=%d) shutdown status=%d", rank, worker.pid, status
                )
        for channel in sockets:
            channel.close()


class RankProcesses:
    def __init__(self, args):
        if sys.platform != "linux":
            raise RuntimeError("V2 process ranks require Linux")
        workers = []
        self._workers = workers
        sockets = []
        stopping = threading.Event()
        self.close = weakref.finalize(self, _close, workers, sockets, stopping)
        self.channels = []
        try:
            for rank in range(args.tp // getattr(args, "nnodes", 1)):
                command, child_command = socket.socketpair()
                result, child_result = socket.socketpair()
                sockets.extend([command, result])
                with child_command, child_result:
                    fds = (child_command.fileno(), child_result.fileno())
                    cmd = [
                        sys.executable,
                        "-m",
                        "infinilm.v2.server.rank_process",
                        str(os.getpid()),
                        str(fds[0]),
                        str(fds[1]),
                        args.model,
                    ]
                    if getattr(args, "skip_load", False):
                        cmd.append("--skip-load")
                    proc = subprocess.Popen(cmd, pass_fds=fds, stdin=subprocess.DEVNULL)
                    workers.append(proc)
                    logger.info(
                        "V2 rank executor=process rank=%d pid=%d", rank, proc.pid
                    )
                    self.channels.append((command.fileno(), result.fileno()))
            threading.Thread(
                target=_monitor,
                args=(workers, sockets, stopping),
                daemon=True,
                name="v2-rank-monitor",
            ).start()
        except BaseException:
            _terminate(workers)
            self.close()
            raise


def _serve():
    import ctypes
    import json
    import signal

    parent, command, result = map(int, sys.argv[1:4])
    # Ensure ranks also exit on a hard coordinator crash mid-collective.
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0 or os.getppid() != parent:
        raise RuntimeError("V2 rank parent is unavailable")
    from infinilm.modeling_utils import load_model_state_dict_by_file, parse_dtype
    from infinilm.v2 import _native_v2
    from infinilm.v2.server.weight_ownership import owns_weight

    class LocalWeights:
        def __init__(self, worker, config, rank, ep):
            self.worker = worker
            self.hf_config = json.loads(config)
            self.loaded = set()
            self.rank = rank
            self.ep = ep

        def state_dict_keyname(self):
            return self.worker.state_dict_keyname()

        def state_dict(self):
            return self.worker.state_dict()

        def load_state_dict(self, state_dict, strict=True):
            params = {}
            for key, value in state_dict.items():
                if self.ep > 1 and not owns_weight(
                    self.hf_config, key, self.rank, self.ep
                ):
                    continue
                if key in self.loaded:
                    raise ValueError(f"duplicate parameter: {key}")
                params[key] = value._underlying
            self.worker.load_params(params, strict)
            self.loaded.update(params)

        def process_weights_after_loading(self):
            missing = set(self.worker.required_keys()) - self.loaded
            if missing:
                raise ValueError(f"missing rank weights: {sorted(missing)[:5]}")
            self.worker.preprocess()

    def load(worker, config, rank, ep):
        if "--skip-load" in sys.argv[5:]:
            return
        model = LocalWeights(worker, config, rank, ep)
        cfg = model.hf_config.get("text_config", model.hf_config)
        load_model_state_dict_by_file(
            model,
            sys.argv[4],
            dtype=parse_dtype(cfg.get("torch_dtype") or cfg.get("dtype")),
        )

    _native_v2._run_rank(command, result, load)


if __name__ == "__main__":
    _serve()
