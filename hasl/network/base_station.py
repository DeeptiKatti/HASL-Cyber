"""
hasl/network/base_station.py

The Base Station as its own PROCESS (like a real ground station). It owns one Node (its own TCP
and UDP sockets) and the server half of the real ViT: ServerViT(cut) = blocks[cut:12] + norm + head.

For every message it receives (from the LAST relay of the route, never directly from a far source):
  * reassembles the tensor (missing UDP packets -> zero bytes; counted)
  * checks the sha256 of what arrived against the source's sha256
  * runs ServerViT(cut) (time MEASURED)
  * sends an ACK back along the reverse route with its counters and the output logits

Run (normally started by experiments/run_mission.py):
    python -m hasl.network.base_station --n-drones 15 --expect 5 --transport tcp
"""

import argparse
import base64
import sys
import threading
import time

import numpy as np
import torch

from hasl.config import load_config
from hasl.network import protocol as P
from hasl.network.node import BS, Node

READY = "BASE_STATION_READY"


def make_vit_deliver(cfg):
    """Return on_deliver(header, chunks, record) that runs the real ViT server half."""
    from hasl.models.split_vit import ServerViT
    from hasl.models.vit import load_vit

    load_vit()
    servers, lock = {}, threading.Lock()

    def on_deliver(h, chunks, rec):
        payload, missing = P.reassemble(chunks, h)
        sha_ok = P.sha256(payload) == h["sha256"]
        x = torch.from_numpy(P.bytes_to_tensor(payload, h["dtype"], h["shape"]).astype(np.float32))
        with lock:                                   # one inference at a time
            if h["cut"] not in servers:
                servers[h["cut"]] = ServerViT(h["cut"]).eval()
            t0 = time.perf_counter()
            with torch.no_grad():
                logits = servers[h["cut"]](x)
            dt = time.perf_counter() - t0
        out = logits[0].numpy().astype("<f4")
        return {"missing_packets": len(missing), "sha256_ok": sha_ok, "server_compute_s": dt,
                "t_infer_done": time.time(), "top1": int(out.argmax()),
                "logits_f32_b64": base64.b64encode(out.tobytes()).decode("ascii")}

    return on_deliver


def known_nodes(n_drones):
    return [BS] + [f"Drone_{i}" for i in range(1, n_drones + 1)]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-drones", type=int, required=True)
    ap.add_argument("--expect", type=int, required=True, help="exit after this many messages are ACKed")
    ap.add_argument("--transport", choices=["tcp", "udp"])
    ap.add_argument("--packet-size", type=int)
    ap.add_argument("--idle-timeout", type=float, default=300.0)
    a = ap.parse_args(argv)

    cfg = load_config()
    if a.transport:
        cfg["network"]["transport"] = a.transport
    if a.packet_size:
        cfg["network"]["packet_size_bytes"] = a.packet_size

    deliver = make_vit_deliver(cfg)
    done = {"n": 0}
    cond = threading.Condition()

    def counted(h, chunks, rec):
        res = deliver(h, chunks, rec)
        with cond:
            done["n"] += 1
            cond.notify_all()
        return res

    node = Node(BS, cfg, known_nodes(a.n_drones), energy=None, on_deliver=counted,
                log=lambda s: print(s, flush=True)).start()
    print(f"Base Station listening on {cfg['network']['host']}:{node.port} "
          f"({cfg['network']['transport'].upper()}, packet {cfg['network']['packet_size_bytes']} B)", flush=True)
    print(READY, flush=True)
    with cond:
        ok = cond.wait_for(lambda: done["n"] >= a.expect, timeout=a.idle_timeout)
    time.sleep(0.5)                                  # let the last ACK leave
    node.stop()
    print(f"Base Station: {done['n']} message(s) processed, shutting down "
          f"({'complete' if ok else 'TIMEOUT'}).", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
