"""Two-node V2 step smoke launcher. Use only on a trusted private network."""

import argparse
import os
import socket
import struct
import time


def connect(host, port, rank):
    if rank == 0:
        with socket.create_server((host, port)) as listener:
            listener.settimeout(60)
            return listener.accept()[0]
    deadline = time.monotonic() + 60
    while True:
        try:
            return socket.create_connection((host, port), timeout=5)
        except OSError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.25)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dist-init-addr", required=True)
    parser.add_argument("--node-rank", type=int, choices=[0, 1], required=True)
    parser.add_argument("--local-devices", type=int, default=1)
    parser.add_argument("probe")
    args = parser.parse_args()
    host, port = args.dist_init_addr.rsplit(":", 1)
    if not 0 < int(port) < 65535 or args.local_devices < 1:
        parser.error("need two consecutive TCP ports and at least one local device")
    with connect(host, int(port), args.node_rank) as peer:
        peer.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        peer.settimeout(60)
        hello = struct.pack("!4sI", b"V2S1", args.local_devices)
        peer.sendall(hello)
        with peer.makefile("rb") as reader:
            data = reader.read(len(hello))
        if data != hello:
            raise ValueError("mismatched probe protocol or device count")
        peer.setblocking(True)
        for option in (socket.SO_SNDTIMEO, socket.SO_RCVTIMEO):
            peer.setsockopt(socket.SOL_SOCKET, option, struct.pack("ll", 90, 0))
        peer.set_inheritable(True)
        os.execv(
            args.probe,
            [
                args.probe,
                host,
                str(int(port) + 1),
                str(args.node_rank),
                str(args.local_devices),
                str(peer.fileno()),
            ],
        )


if __name__ == "__main__":
    main()
