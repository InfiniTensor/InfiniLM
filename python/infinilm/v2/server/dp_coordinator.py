"""V2 node bootstrap and HTTP placement. All per-step work remains in C++."""

import asyncio
import hashlib
import ipaddress
import json
import logging
import os
import secrets
import socket
import struct
import subprocess
import sys
import threading
import time
from contextlib import ExitStack

logger = logging.getLogger(__name__)


def parse_address(value):
    try:
        host, port = value.rsplit(":", 1)
        address = ipaddress.IPv4Address(host)
        if not address.is_unspecified and 0 < int(port) < 65535:
            return str(address), int(port)
    except (AttributeError, ValueError):
        pass
    raise ValueError(
        "multi-node EP requires --dist-init-addr IPv4:port and the next port free"
    )


def _connect(endpoint):
    deadline = time.monotonic() + 180
    while True:
        try:
            return socket.create_connection(endpoint, timeout=5)
        except OSError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.5)


def _read(sock, size):
    data = bytearray()
    while len(data) < size:
        chunk = sock.recv(size - len(data))
        if not chunk:
            raise ConnectionError("DP peer closed during bootstrap")
        data.extend(chunk)
    return data


def _register(args, stack):
    # Dedicated trusted cluster network. Never deserialize Python objects.
    host, port = parse_address(args.dist_init_addr)
    fields = (
        "nnodes",
        "rank_executor",
        "tp",
        "dp_size",
        "ep_size",
        "device",
        "attn",
        "moe_runner_backend",
        "moe_a2a_backend",
        "dp_comm_strategy",
        "skip_load",
        "block_size",
        "chunked_prefill_size",
        "max_num_batched_tokens",
        "moe_align_block_size",
        "enable_graph",
        "cuda_graph_bs_decode",
        "cuda_graph_max_bs_decode",
        "num_blocks",
        "max_batch_size",
    )
    digest = hashlib.sha256(
        json.dumps([getattr(args, name) for name in fields]).encode()
    )
    with open(os.path.join(args.model, "config.json"), "rb") as config:
        digest.update(config.read())
    signature = digest.digest()
    hello = struct.Struct("!4sIH32s")
    peers = {}
    addresses = {}
    if args.node_rank:
        sock = stack.enter_context(_connect((host, port)))
        peers[0] = sock
        local = sock.getsockname()[0]
    else:
        local = host
    http = stack.enter_context(socket.create_server((local, 0)))
    local_port = http.getsockname()[1]
    if args.node_rank:
        sock.settimeout(180)
        sock.sendall(hello.pack(b"DP02", args.node_rank, local_port, signature))
        key = _read(sock, 32).hex()
    else:
        key = secrets.token_hex(32)
        addresses[0] = f"http://{host}:{local_port}"
        with socket.create_server((host, port)) as listener:
            listener.settimeout(180)
            while len(peers) < args.nnodes - 1:
                conn, address = listener.accept()
                stack.enter_context(conn)
                conn.settimeout(180)
                magic, rank, worker_port, check = hello.unpack(_read(conn, hello.size))
                if (
                    magic != b"DP02"
                    or check != signature
                    or not 0 < rank < args.nnodes
                    or rank in peers
                    or not worker_port
                ):
                    raise ValueError(
                        f"invalid DP registration from node {rank}: check model and topology"
                    )
                peers[rank] = conn
                addresses[rank] = f"http://{address[0]}:{worker_port}"
        for conn in peers.values():
            conn.sendall(bytes.fromhex(key))
    ordered = [peers[r] for r in sorted(peers)]
    for conn in ordered:
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        conn.settimeout(1800)
    args.step_peers = [s.fileno() for s in ordered]
    logger.info(
        "V2 DP node %d/%d registered, local workers=%d",
        args.node_rank,
        args.nnodes,
        args.tp // args.nnodes,
    )
    return http, ordered, [addresses[r] for r in sorted(addresses)], key


def _ready(peers, rank):
    # Wait for the slowest weight loader before the first native step.
    for conn in peers:
        if rank:
            conn.sendall(b"R")
        if _read(conn, 1) != b"R":
            raise ConnectionError("invalid DP readiness handshake")
    for conn in peers:
        if not rank:
            conn.sendall(b"R")
        conn.setblocking(True)
        for option in (socket.SO_SNDTIMEO, socket.SO_RCVTIMEO):
            conn.setsockopt(socket.SOL_SOCKET, option, struct.pack("ll", 300, 0))


def _watch_steps(engine, done, timeout, rank):
    """A stalled device collective cannot be unwound by the HTTP event loop."""
    previous = 0
    since = time.monotonic()
    while not done.wait(min(1.0, timeout / 4)):
        step = engine.active_cluster_step
        now = time.monotonic()
        if step != previous:
            previous, since = step, now
        elif step and now - since >= timeout and engine.active_cluster_step == step:
            logger.critical(
                "V2 EP watchdog: node %d stalled at step %d for %.1f s",
                rank,
                step,
                now - since,
            )
            # The gateway observes pipe EOF. Other owners will either detect
            # socket loss or expire their own watchdog in the same collective.
            os._exit(86)


def run_cluster(args, server_type):
    import uvicorn
    from starlette.responses import Response

    with ExitStack() as stack:
        listener, peers, addresses, key = _register(args, stack)
        engine = server_type(args)
        app = engine.build_app()

        async def private(scope, receive, send):
            if scope["type"] == "http" and not secrets.compare_digest(
                dict(scope["headers"]).get(b"x-v2-session", b""), key.encode()
            ):
                return await Response(status_code=403)(scope, receive, send)
            await app(scope, receive, send)

        _ready(peers, args.node_rank)
        child = None
        if not args.node_rank:
            child = subprocess.Popen(
                [sys.executable, os.path.abspath(__file__)],
                stdin=subprocess.PIPE,
                text=True,
            )
            child.stdin.write(
                json.dumps(
                    dict(
                        host=args.host,
                        port=args.port,
                        nodes=addresses,
                        key=key,
                        max_bytes=args.max_request_bytes,
                        capacity=engine.max_outstanding,
                    )
                )
                + "\n"
            )
            child.stdin.flush()
        worker = uvicorn.Server(
            uvicorn.Config(
                private, interface="asgi3", log_level="info", access_log=False
            )
        )

        async def serve():
            task = asyncio.create_task(worker.serve(sockets=[listener]))
            try:
                while not task.done():
                    if (
                        engine.engine.cluster_stopped
                        or engine.execution_failed
                        or (child and child.poll() is not None)
                    ):
                        worker.should_exit = True
                        break
                    await asyncio.sleep(0.25)
            finally:
                worker.should_exit = True
                await task

        done = threading.Event()
        watchdog = threading.Thread(
            target=_watch_steps,
            args=(engine.engine, done, args.watchdog_timeout or 300, args.node_rank),
            name="v2-ep-watchdog",
            daemon=True,
        )
        watchdog.start()
        try:
            asyncio.run(serve())
        finally:
            done.set()
            watchdog.join()
            if child:
                child.stdin.close()
                child.terminate()
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()


class Placement:
    """Reserve before forwarding. Never retry an admitted stream on a peer."""

    def __init__(self, nodes, capacity):
        self.nodes = nodes
        self.capacity = capacity
        self.running = [0] * len(nodes)
        self.cursor = 0

    def reserve(self):
        count = len(self.nodes)
        owner = min(
            range(count), key=lambda i: (self.running[i], (i - self.cursor) % count)
        )
        if self.running[owner] >= self.capacity:
            return None
        self.running[owner] += 1
        self.cursor = (owner + 1) % count
        return owner


async def gateway(config):
    from aiohttp import ClientError, ClientSession, ClientTimeout, TCPConnector, web

    nodes = config["nodes"]
    placement = Placement(nodes, config["capacity"])
    app = web.Application(client_max_size=config["max_bytes"])
    async with ClientSession(
        headers={"x-v2-session": config["key"]},
        connector=TCPConnector(limit=0),
        timeout=ClientTimeout(total=None, sock_connect=5),
    ) as client:

        async def health(request):
            async def status(node):
                async with client.get(node + "/health", timeout=5) as r:
                    r.raise_for_status()
                    return await r.json()

            try:
                results = await asyncio.gather(*(status(n) for n in nodes))
            except (ClientError, asyncio.TimeoutError):
                raise web.HTTPServiceUnavailable(text="DP world unavailable")
            return web.json_response(
                {
                    "status": "ok",
                    "engine": "native-v2",
                    "nodes": results,
                    "running": placement.running,
                }
            )

        async def forward(request):
            body = await request.read()
            generation = request.method == "POST"
            owner = placement.reserve() if generation else 0
            if owner is None:
                raise web.HTTPServiceUnavailable(text="all DP owners busy")
            response = None
            try:
                async with client.request(
                    request.method,
                    nodes[owner] + request.path,
                    data=body,
                    headers={"Content-Type": "application/json"},
                    allow_redirects=False,
                ) as r:
                    response = web.StreamResponse(
                        status=r.status,
                        headers={
                            "Content-Type": r.headers.get(
                                "Content-Type", "application/json"
                            ),
                            "X-V2-Node": str(owner),
                        },
                    )
                    await response.prepare(request)
                    async for chunk in r.content.iter_any():
                        await response.write(chunk)
                    await response.write_eof()
                    return response
            except (ClientError, asyncio.TimeoutError):
                if response is not None and response.prepared:
                    raise
                raise web.HTTPServiceUnavailable(text="DP worker unavailable")
            finally:
                if generation:
                    placement.running[owner] -= 1

        app.router.add_get("/health", health)
        app.router.add_get("/v1/models", forward)
        app.router.add_post("/v1/chat/completions", forward)
        runner = web.AppRunner(app, handler_cancellation=True)
        await runner.setup()
        try:
            await web.TCPSite(runner, config["host"], config["port"]).start()
            logger.info(
                "V2 DP coordinator ready: %s:%d owners=%d",
                config["host"],
                config["port"],
                len(nodes),
            )
            # Parent owns the write end; EOF also handles an unclean exit.
            await asyncio.to_thread(sys.stdin.read)
        finally:
            await runner.cleanup()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(gateway(json.loads(sys.stdin.readline())))
