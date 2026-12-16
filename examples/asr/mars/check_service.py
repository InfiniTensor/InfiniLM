"""Exercise the real ASR HTTP handler with an ephemeral loopback port."""

import runpy
import sys
import threading
from pathlib import Path

import service
from test_http import check


def main(model):
    service.name = model
    service.engine = service.Batcher(model)
    with service.Server(("127.0.0.1", 0), service.Handler) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            port = str(server.server_port)
            check(port)
            sys.argv[1] = port
            for script in ("meeting_score.py", "load_http.py"):
                runpy.run_path(str(Path(service.__file__).with_name(script)))
        finally:
            server.shutdown()
            thread.join()


if __name__ == "__main__":
    main(sys.argv[1])
