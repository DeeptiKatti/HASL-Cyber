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
from hasl.network.node import BS, Node, known_nodes  # noqa: F401  (known_nodes re-exported)

READY = "BASE_STATION_READY"


PAYLOAD_KINDS = ("smashed", "image_raw", "image_jpeg")
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def normalize_uint8(rgb):
    """uint8 HxWx3 RGB -> normalised [1, 3, H, W] float32 (= ToTensor + Normalize of preprocess.py)."""
    x = (rgb.astype(np.float32) / 255.0 - _MEAN) / _STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))[None]


def decode_payload(h, payload):
    """Turn a received payload into the model input. Returns (tensor, cut) where cut = 0 means the
    FULL ViT runs at the Base Station (baselines that send the image instead of smashed data)."""
    kind = h.get("payload_kind", "smashed")
    if kind not in PAYLOAD_KINDS:
        raise P.ProtocolError(f"payload_kind {kind!r} not allowed")
    arr = P.bytes_to_tensor(payload, h["dtype"], h["shape"])
    if kind == "smashed":
        if h["dtype"] == "int8":                    # symmetric per-tensor quantisation
            return torch.from_numpy(arr.astype(np.float32) * np.float32(h["q_scale"])), h["cut"]
        return torch.from_numpy(arr.astype(np.float32)), h["cut"]
    if kind == "image_raw":
        return normalize_uint8(arr), 0
    import cv2                                       # image_jpeg
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise P.ProtocolError("JPEG payload could not be decoded")
    return normalize_uint8(bgr[:, :, ::-1]), 0


def make_vit_deliver(cfg):
    """Return on_deliver(header, chunks, record) that runs the real ViT server half
    (or the full ViT for the image baselines). server_compute_s includes the JPEG decode."""
    from hasl.models.split_vit import ServerViT
    from hasl.models.vit import load_vit

    full = load_vit()
    servers, lock = {}, threading.Lock()

    def on_deliver(h, chunks, rec):
        payload, missing = P.reassemble(chunks, h)
        sha_ok = P.sha256(payload) == h["sha256"]
        with lock:                                   # one inference at a time
            kind_cut = h["cut"] if h.get("payload_kind", "smashed") == "smashed" else 0
            if kind_cut and kind_cut not in servers:   # building the server half is not inference time
                servers[kind_cut] = ServerViT(kind_cut).eval()
            t0 = time.perf_counter()                 # decode (tensor / JPEG) + inference
            x, cut = decode_payload(h, payload)
            with torch.no_grad():
                logits = servers[cut](x) if cut else full(x)
            dt = time.perf_counter() - t0
        out = logits[0].numpy().astype("<f4")
        return {"missing_packets": len(missing), "sha256_ok": sha_ok, "server_compute_s": dt,
                "t_infer_done": time.time(), "top1": int(out.argmax()),
                "logits_f32_b64": base64.b64encode(out.tobytes()).decode("ascii")}

    return on_deliver


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-drones", type=int, required=True)
    ap.add_argument("--expect", type=int, required=True, help="exit after this many messages are ACKed")
    ap.add_argument("--transport", choices=["tcp", "udp"])
    ap.add_argument("--packet-size", type=int)
    ap.add_argument("--idle-timeout", type=float, default=300.0)
    ap.add_argument("--channel-seed", type=int, help="seed of the MODELED loss channel (Phase 5 seeds)")
    ap.add_argument("--base-port", type=int, help="network.base_port of the orchestrator")
    a = ap.parse_args(argv)

    cfg = load_config()
    if a.transport:
        cfg["network"]["transport"] = a.transport
    if a.packet_size:
        cfg["network"]["packet_size_bytes"] = a.packet_size
    if a.channel_seed is not None:
        cfg["channel"]["seed"] = a.channel_seed
    if a.base_port:
        cfg["network"]["base_port"] = a.base_port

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
