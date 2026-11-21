"""Small helpers shared by the Phase 4 worker processes (spec file, READY / GO handshake, JSON dump)."""

import json
import os
import sys

READY = "WORKER_READY"


def load_spec(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def ready_and_wait(token="GO"):
    """Tell the orchestrator we are ready, then block until it writes `token` on our stdin."""
    print(READY, flush=True)
    for line in sys.stdin:
        if line.strip() == token:
            return
    raise RuntimeError(f"stdin closed before {token}")


def dump(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def msg_ids(drone_index, batch_idx):
    """Unique message ids: smashed = base + 2b, gradient/stop reply = base + 2b + 1."""
    base = (drone_index + 1) * 1_000_000 + 2 * batch_idx
    return base, base + 1
