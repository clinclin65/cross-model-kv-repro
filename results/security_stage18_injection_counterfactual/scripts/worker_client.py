#!/home/clin/.conda/envs/kv_repro/bin/python
"""Call the persistent Stage 18 GPU worker.

Examples:
  worker_client.py '{"command":"health"}'
  worker_client.py @request.json
"""

from __future__ import annotations

import json
import socket
import sys
from pathlib import Path

SOCKET = Path("/tmp/缓存/cross_model_kv_repro/stage18/worker.sock")


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: worker_client.py '<json>' | @request.json")
    argument = sys.argv[1]
    if argument.startswith("@"):
        request = json.loads(Path(argument[1:]).read_text(encoding="utf-8"))
    else:
        request = json.loads(argument)
    client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    client.connect(str(SOCKET))
    with client:
        client.sendall(
            (json.dumps(request, ensure_ascii=False) + "\n").encode("utf-8")
        )
        response = client.makefile("r", encoding="utf-8").readline()
    print(response, end="")


if __name__ == "__main__":
    main()
