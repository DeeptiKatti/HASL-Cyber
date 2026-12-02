"""
experiments/run_mission.py   (Phase 3: real multi-hop network with the real ViT split)

What happens:
  1. Start the Base Station PROCESS (hasl.network.base_station): its own sockets + ServerViT.
  2. In this process ("the swarm") start one Node per drone, each with its OWN TCP + UDP socket.
  3. K source drones run AT THE SAME TIME (one thread each):
       battery-aware scheduler -> cut (Weak 2 / Medium 4 / Strong 6 blocks, one tier lower if < 20 %)
       ClientViT(cut) on a real DOTA image            (compute MEASURED; shared model; per-tier
                                                       torch threads = emulated hardware)
       PSO route on the current batteries              (hasl.swarm.routing)
       send the smashed data hop by hop                (relays really receive + forward)
       wait for the ACK coming back along the reverse route
  4. Write outputs/logs/mission_log.csv (one row per source) and outputs/logs/hop_log.csv
     (one row per node per message); save outputs/logs/swarm_state.json (batteries persist).

Run:
    python -m experiments.run_mission                         # config defaults (15 drones, 5 sources, TCP)
    python -m experiments.run_mission --transport udp
    python -m experiments.run_mission --dtype float16 --packet-size 1024
    python -m experiments.run_mission --demo --sources 3      # jury demo: logs go to outputs/demo/
"""

import argparse
import base64
import csv
import math
import os
import subprocess
import sys
import threading
import time
from datetime import datetime

import cv2
import numpy as np
import torch
from PIL import Image

from hasl.config import PROJECT_ROOT, ensure_output_dirs, load_config
from hasl.data.preprocess import load_and_preprocess
from hasl.models.split_vit import ClientViT
from hasl.models.vit import load_vit
from hasl.network import protocol as P
from hasl.network.base_station import READY, known_nodes
from hasl.network.channel import air_delay_s, loss_probability
from hasl.network.node import BS, Node
from hasl.swarm.energy import compute_energy_j
from hasl.swarm.routing import pso_route
from hasl.swarm.scheduler import BatteryAwareScheduler
from hasl.swarm.state import SwarmState

MISSION_COLUMNS = [
    "run_id", "timestamp", "n_drones", "transport", "packet_size_B", "smashed_dtype",
    "source", "tier", "vit_blocks", "route", "num_relays_MEASURED",
    "hop_distances_m_MODELED", "total_distance_m_MODELED", "hop_loss_prob_MODELED",
    "image_id", "jpeg_bytes_MEASURED", "input224_jpeg_bytes_MEASURED", "smashed_bytes_MEASURED",
    "header_bytes_MEASURED", "n_packets",
    "packets_sent_source_MEASURED", "packets_received_bs_MEASURED", "packets_dropped_modeled_MEASURED",
    "packets_lost_real_MEASURED", "retransmissions_MEASURED", "packet_delivery_ratio_MEASURED",
    "client_compute_s_MEASURED", "server_compute_s_MEASURED", "loopback_transfer_s_MEASURED",
    "per_hop_loopback_s_MEASURED", "air_delay_s_MODELED", "e2e_delay_s_MODELED", "e2e_wallclock_s_MEASURED",
    "throughput_loopback_bps_MEASURED", "throughput_air_bps_MODELED",
    "energy_compute_source_J_MODELED", "energy_tx_source_J_MODELED", "energy_rx_source_J_MODELED",
    "energy_relays_J_MODELED", "energy_total_J_MODELED",
    "battery_start_pct_source_MODELED", "battery_end_pct_source_MODELED", "relay_battery_start_end_pct_MODELED",
    "tensor_sha256_ok_MEASURED", "missing_packets_at_bs_MEASURED",
    "logits_max_abs_diff_vs_full_MEASURED", "top1_matches_full_MEASURED", "error",
]

HOP_COLUMNS = [
    "run_id", "transport", "source", "msg_id", "node", "role", "hop_index",
    "packets_rx_MEASURED", "packets_dropped_modeled_MEASURED", "packets_kept_MEASURED", "packets_lost_real_MEASURED",
    "packets_tx_MEASURED", "retransmissions_MEASURED", "nack_rounds_MEASURED",
    "bytes_rx_MEASURED", "bytes_tx_MEASURED", "ctrl_bytes_rx_MEASURED", "ctrl_bytes_tx_MEASURED",
    "ack_bytes_rx_MEASURED", "ack_bytes_tx_MEASURED",
    "t_rx_first_MEASURED", "t_rx_last_MEASURED", "t_rx_done_MEASURED", "t_tx_start_MEASURED", "t_tx_done_MEASURED",
    "dist_prev_m_MODELED", "dist_next_m_MODELED",
    "energy_compute_J_MODELED", "energy_tx_J_MODELED", "energy_rx_J_MODELED",
    "battery_start_pct_MODELED", "battery_end_pct_MODELED",
]


# ============================================================================ helpers
def pick_images(cfg, k):
    if cfg["mission"]["images"]:
        names = cfg["mission"]["images"][:k]
    else:
        names = []
        for n in sorted(os.listdir(cfg["paths"]["val_images"])):
            if n.lower().endswith(".png") and Image.open(os.path.join(cfg["paths"]["val_images"], n)).size == (1024, 1024):
                names.append(n)
            if len(names) == k:
                break
    return [os.path.join(cfg["paths"]["val_images"], n) for n in names]


def jpeg_sizes(path, quality):
    """MEASURED: OpenCV JPEG size of the full tile and of the 224x224 model input (q = quality)."""
    img = cv2.imread(path)
    ok1, full = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    ok2, small = cv2.imencode(".jpg", cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA),
                              [cv2.IMWRITE_JPEG_QUALITY, quality])
    return len(full), len(small)


def start_base_station(cfg, n_drones, expect, transport, packet_size, verbose=True):
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    proc = subprocess.Popen(
        [sys.executable, "-m", "hasl.network.base_station", "--n-drones", str(n_drones), "--expect", str(expect),
         "--transport", transport, "--packet-size", str(packet_size),
         "--idle-timeout", str(cfg["mission"]["mission_timeout_s"]),
         "--channel-seed", str(cfg["channel"]["seed"]), "--base-port", str(cfg["network"]["base_port"])],
        cwd=PROJECT_ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace")
    ready = threading.Event()

    def pump():
        for line in proc.stdout:
            line = line.rstrip("\n")
            if line.strip() == READY:
                ready.set()
            if verbose or "Traceback" in line or "Error" in line:
                print(f"[BS] {line}", flush=True)

    threading.Thread(target=pump, daemon=True).start()
    if not ready.wait(cfg["mission"]["server_start_timeout_s"]):
        proc.kill()
        raise RuntimeError("Base Station did not become ready")
    return proc


def fmt(x, nd=6):
    return "" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else x)


# ============================================================================ mission
PHASE5_EXTRA_COLUMNS = ["payload_kind", "route_mode", "payload_bytes_MEASURED", "cpu_wait_s_MEASURED"]


def quantize_int8(x):
    """Symmetric per-tensor int8: q = round(x / s), s = max|x| / 127. Returns (q int8, s)."""
    s = float(np.abs(x).max()) / 127.0 or 1.0
    return np.clip(np.rint(x / s), -127, 127).astype(np.int8), s


def image_uint8_224(path):
    """The 224x224 RGB uint8 model input (same PIL resize as hasl.data.preprocess, before normalisation)."""
    return np.asarray(Image.open(path).convert("RGB").resize((224, 224), Image.BILINEAR), dtype=np.uint8)


def execute_mission(cfg, state, sources, images, run_id, route_mode="pso", payload_kind="smashed", verbose=True):
    """Run ONE mission: every source sends one image at the same time to the Base Station process.
      route_mode   'pso'    = PSO multi-hop route on the current batteries (proposed)
                   'direct' = straight to the Base Station, ONE hop, comm range ignored (baseline;
                              the loss model caps p at loss_p_edge beyond range, energy uses the full d^2)
      payload_kind 'smashed' (network.smashed_dtype float32 / float16 / int8), 'image_jpeg', 'image_raw'
    Measured e2e delay starts when the drone's OWN compute starts; the wait for the shared laptop CPU
    (other drones' compute) is logged separately as cpu_wait_s_MEASURED. Returns rows and routes."""
    net, m = cfg["network"], cfg["mission"]
    transport, dtype, psize = net["transport"], net["smashed_dtype"], net["packet_size_bytes"]
    n_drones = len(state.drones)
    bs_pos = tuple(cfg["swarm"]["base_station_pos"])
    positions, tiers = state.positions(), state.tiers()
    coords = dict(positions, **{BS: bs_pos})
    sched = BatteryAwareScheduler(cfg)
    say = (lambda s: print(s, flush=True)) if verbose else (lambda s: None)

    # ---- inputs + reference outputs (verification only, outside all timings)
    load_vit()
    inputs, refs, jpegs, raw224 = {}, {}, {}, {}
    for src, path in zip(sources, images):
        inputs[src] = load_and_preprocess(path).unsqueeze(0)
        raw224[src] = image_uint8_224(path)
        with torch.no_grad():
            refs[src] = load_vit()(inputs[src])[0].numpy()
        jpegs[src] = jpeg_sizes(path, m["jpeg_quality"])
    clients = {}
    default_threads = torch.get_num_threads()
    compute_lock = threading.Lock()

    # ---- Base Station process, then the drone nodes
    bs_proc = start_base_station(cfg, n_drones, len(sources), transport, psize, verbose=verbose)
    nodes = {}
    t_mission = time.time()
    try:
        for name in positions:
            nodes[name] = Node(name, cfg, known_nodes(n_drones), energy=state.consume, log=say).start()

        results = {}

        def run_source(i, src, path):
            msg_id = i + 1
            node, tier = nodes[src], tiers[src]
            rec = node.record(msg_id, "source", 0)
            res = {"src": src, "msg_id": msg_id, "image": os.path.basename(path), "error": None}
            try:
                pct = state.battery_pct(src)
                cut = sched.blocks_for(tier, pct) if payload_kind == "smashed" else 0
                res["cut"] = cut
                if payload_kind == "smashed" and pct < sched.threshold and cut != cfg["tiers"][tier]["vit_blocks"]:
                    print(f"[{src}] battery {pct:.1f}% < {sched.threshold:g}% -> {tier} drops to {cut} blocks",
                          flush=True)
                extra = {"payload_kind": payload_kind}
                t_req = time.time()
                with compute_lock:                         # emulated hardware: per-tier CPU threads
                    t_start = time.time()                  # measured delay starts with OWN compute
                    if cut and cut not in clients:
                        clients[cut] = ClientViT(cut).eval()
                    torch.set_num_threads(cfg["tiers"][tier]["torch_threads"])
                    t0 = time.perf_counter()
                    if payload_kind == "smashed":
                        with torch.no_grad():
                            z = clients[cut](inputs[src]).numpy()
                        if dtype == "int8":
                            arr, extra["q_scale"] = quantize_int8(z)
                        else:
                            arr = z.astype(dtype)
                    elif payload_kind == "image_jpeg":
                        ok, enc = cv2.imencode(".jpg", np.ascontiguousarray(raw224[src][:, :, ::-1]),
                                               [cv2.IMWRITE_JPEG_QUALITY, m["jpeg_quality"]])
                        if not ok:
                            raise RuntimeError("JPEG encode failed")
                        arr = enc.reshape(-1).astype(np.uint8)
                    elif payload_kind == "image_raw":
                        arr = raw224[src]
                    else:
                        raise ValueError(payload_kind)
                    res["client_compute_s"] = time.perf_counter() - t0
                    torch.set_num_threads(default_threads)
                res["cpu_wait_s"] = t_start - t_req
                node.spend(rec, compute_energy_j(cfg["tiers"][tier]["cpu_power_w"], res["client_compute_s"]), "compute")

                if route_mode == "direct":
                    route = [src, BS]
                else:
                    route_res = pso_route(src, positions, state.snapshot_pct(), bs_pos, cfg)
                    if not route_res.feasible:
                        raise RuntimeError("no route to the Base Station")
                    route = route_res.route
                hops = [math.dist(coords[a], coords[b]) for a, b in zip(route[:-1], route[1:])]
                payload, dname, shape = P.tensor_to_bytes(arr)
                header = P.make_header(msg_id, src, route, cut, payload, dname, shape, psize,
                                       os.path.basename(path), hops)
                header.update(extra)
                res.update(route=route, hops=hops, header=header, t_start=t_start)
                node.originate(header, payload)
                res["ack"] = node.wait_ack(msg_id, m["mission_timeout_s"])
                res["t_ack"] = time.time()
            except Exception as e:
                res["error"] = f"{type(e).__name__}: {e}"
                print(f"[{src}] FAILED: {res['error']}", flush=True)
            results[src] = res

        threads = [threading.Thread(target=run_source, args=(i, s, p)) for i, (s, p) in enumerate(zip(sources, images))]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        time.sleep(0.2)
    finally:
        for n in nodes.values():
            n.stop()
        try:
            bs_rc = bs_proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            bs_proc.kill()
            bs_rc = None
    wall = time.time() - t_mission

    # ---- build rows
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    mission_rows, hop_rows, routes, errors = [], [], {}, []
    for src in sources:
        r = results[src]
        row = {c: "" for c in MISSION_COLUMNS + PHASE5_EXTRA_COLUMNS}
        row.update(run_id=run_id, timestamp=ts, n_drones=n_drones, transport=transport, packet_size_B=psize,
                   smashed_dtype=dtype if payload_kind == "smashed" else "", source=src, tier=tiers[src],
                   image_id=r["image"], error=r["error"] or "", payload_kind=payload_kind, route_mode=route_mode)
        if r["error"] or "ack" not in r:
            mission_rows.append(row)
            errors.append(src)
            continue
        h, route, hops, bs = r["header"], r["route"], r["hops"], r["ack"]["bs"]
        routes[src] = route
        recs = [nodes[n].records[r["msg_id"]] for n in route[:-1]] + [bs]
        senders, receivers = recs[:-1], recs[1:]
        air = sum(air_delay_s(s["hop_bits_tx"], d, cfg["radio"]["bitrate_bps"]) for s, d in zip(senders, hops))
        loop_s = bs["t_rx_done"] - recs[0]["t_tx_start"]
        out = np.frombuffer(base64.b64decode(bs["logits_f32_b64"]), dtype="<f4")
        e2e_model = r["client_compute_s"] + air + bs["server_compute_s"]
        relays = recs[1:-1]
        e_rel = sum(x["energy_tx_j"] + x["energy_rx_j"] + x["energy_compute_j"] for x in relays)
        src_rec = recs[0]
        row.update({
            "vit_blocks": r["cut"], "route": "->".join(route), "num_relays_MEASURED": len(route) - 2,
            "hop_distances_m_MODELED": ";".join(f"{d:.2f}" for d in hops),
            "total_distance_m_MODELED": f"{sum(hops):.2f}",
            "hop_loss_prob_MODELED": ";".join(f"{loss_probability(d, cfg):.4f}" for d in hops),
            "jpeg_bytes_MEASURED": jpegs[src][0], "input224_jpeg_bytes_MEASURED": jpegs[src][1],
            "smashed_bytes_MEASURED": h["payload_bytes"] if payload_kind == "smashed" else "",
            "payload_bytes_MEASURED": h["payload_bytes"],
            "header_bytes_MEASURED": len(P.encode_frame({"type": "DATA_TCP", "header": h, "hop_index": 1, "count": h["n_packets"]})),
            "n_packets": h["n_packets"],
            "packets_sent_source_MEASURED": src_rec["packets_tx"],
            "packets_received_bs_MEASURED": bs["packets_kept"],
            "packets_dropped_modeled_MEASURED": sum(x["packets_dropped_modeled"] for x in receivers),
            "packets_lost_real_MEASURED": sum(x["packets_lost_real"] for x in receivers),
            "retransmissions_MEASURED": sum(x["retransmissions"] for x in senders),
            "packet_delivery_ratio_MEASURED": f"{bs['packets_kept'] / h['n_packets']:.4f}",
            "client_compute_s_MEASURED": fmt(r["client_compute_s"]),
            "cpu_wait_s_MEASURED": fmt(r["cpu_wait_s"]),
            "server_compute_s_MEASURED": fmt(bs["server_compute_s"]),
            "loopback_transfer_s_MEASURED": fmt(loop_s),
            "per_hop_loopback_s_MEASURED": ";".join(f"{rv['t_rx_done'] - sd['t_tx_start']:.6f}" for sd, rv in zip(senders, receivers)),
            "air_delay_s_MODELED": fmt(air), "e2e_delay_s_MODELED": fmt(e2e_model),
            "e2e_wallclock_s_MEASURED": fmt(bs["t_infer_done"] - r["t_start"]),
            # time.time() steps ~1 ms on this Windows laptop: a sub-millisecond loopback transfer reads 0 s
            "throughput_loopback_bps_MEASURED": f"{8 * h['payload_bytes'] / loop_s:.0f}" if loop_s > 0 else "",
            "throughput_air_bps_MODELED": f"{8 * h['payload_bytes'] / air:.0f}",
            "energy_compute_source_J_MODELED": fmt(src_rec["energy_compute_j"]),
            "energy_tx_source_J_MODELED": fmt(src_rec["energy_tx_j"]),
            "energy_rx_source_J_MODELED": fmt(src_rec["energy_rx_j"]),
            "energy_relays_J_MODELED": fmt(e_rel),
            "energy_total_J_MODELED": fmt(src_rec["energy_compute_j"] + src_rec["energy_tx_j"] + src_rec["energy_rx_j"] + e_rel),
            "battery_start_pct_source_MODELED": fmt(src_rec["battery_start_pct"], 4),
            "battery_end_pct_source_MODELED": fmt(src_rec["battery_end_pct"], 4),
            "relay_battery_start_end_pct_MODELED": ";".join(
                f"{n}:{x['battery_start_pct']:.4f}->{x['battery_end_pct']:.4f}" for n, x in zip(route[1:-1], relays)),
            "tensor_sha256_ok_MEASURED": bs["sha256_ok"], "missing_packets_at_bs_MEASURED": bs["missing_packets"],
            "logits_max_abs_diff_vs_full_MEASURED": f"{float(np.abs(out - refs[src]).max()):.6g}",
            "top1_matches_full_MEASURED": int(out.argmax()) == int(refs[src].argmax()),
        })
        mission_rows.append(row)
        for node_name, x in zip(route, recs):
            hop_rows.append({
                "run_id": run_id, "transport": transport, "source": src, "msg_id": r["msg_id"], "node": node_name,
                "role": x["role"], "hop_index": x["hop_index"],
                "packets_rx_MEASURED": x["packets_rx"], "packets_dropped_modeled_MEASURED": x["packets_dropped_modeled"],
                "packets_kept_MEASURED": x["packets_kept"], "packets_lost_real_MEASURED": x["packets_lost_real"],
                "packets_tx_MEASURED": x["packets_tx"], "retransmissions_MEASURED": x["retransmissions"],
                "nack_rounds_MEASURED": x["nack_rounds"],
                "bytes_rx_MEASURED": x["bytes_rx"], "bytes_tx_MEASURED": x["bytes_tx"],
                "ctrl_bytes_rx_MEASURED": x["ctrl_bytes_rx"], "ctrl_bytes_tx_MEASURED": x["ctrl_bytes_tx"],
                "ack_bytes_rx_MEASURED": x["ack_bytes_rx"], "ack_bytes_tx_MEASURED": x["ack_bytes_tx"],
                **{f"{t}_MEASURED": fmt(x[t]) for t in ("t_rx_first", "t_rx_last", "t_rx_done", "t_tx_start", "t_tx_done")},
                "dist_prev_m_MODELED": fmt(x["dist_prev_m"], 2), "dist_next_m_MODELED": fmt(x["dist_next_m"], 2),
                "energy_compute_J_MODELED": fmt(x["energy_compute_j"]), "energy_tx_J_MODELED": fmt(x["energy_tx_j"]),
                "energy_rx_J_MODELED": fmt(x["energy_rx_j"]),
                "battery_start_pct_MODELED": fmt(x["battery_start_pct"], 4),
                "battery_end_pct_MODELED": fmt(x["battery_end_pct"], 4),
            })
    ok = not errors and bs_rc == 0
    return {"mission_rows": mission_rows, "hop_rows": hop_rows, "routes": routes, "ok": ok, "bs_rc": bs_rc,
            "errors": errors, "wall_s": wall}


def append_rows(path, cols, rows):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerows(rows)


def _pct(frac):
    """'0.8848' -> '88.48' (the logged fraction, only re-scaled for display); '' -> 'n/a'."""
    return "n/a" if frac in ("", None) else f"{100 * float(frac):.2f}"


def print_summary(rows):
    """One aligned row per source, from the mission rows exactly as they are written to the CSV."""
    head = ["source", "tier", "cut", "route", "PDR (%)", "e2e_delay_s_MODELED", "energy_total_J_MODELED",
            "top1_matches_full_MEASURED"]
    table, failed = [], []
    for r in rows:
        if r["error"] or r["vit_blocks"] == "":
            failed.append((r["source"], r["tier"], r["error"] or "no ACK from the Base Station"))
            continue
        table.append([r["source"], r["tier"], str(r["vit_blocks"]), r["route"],
                      _pct(r["packet_delivery_ratio_MEASURED"]),
                      r["e2e_delay_s_MODELED"] or "n/a", r["energy_total_J_MODELED"] or "n/a",
                      str(r["top1_matches_full_MEASURED"])])
    w = [max([len(h)] + [len(t[i]) for t in table]) for i, h in enumerate(head)]
    line = "  ".join("-" * x for x in w)
    print("\nMISSION SUMMARY")
    print("  ".join(h.ljust(x) for h, x in zip(head, w)))
    print(line)
    for t in table:
        print("  ".join(v.ljust(x) for v, x in zip(t, w)))
    for src, tier, err in failed:
        print(f"{src:<{w[0]}}  {tier:<{w[1]}}  FAILED: {err}")
    print(line)


def run(args):
    """Phase 3 command line: one mission, K sources, rows appended to mission_log.csv / hop_log.csv.
    --demo: the same mission, but the CSVs and swarm_state.json go to outputs/demo/ (outputs/logs/ untouched)."""
    cfg = load_config()
    net = cfg["network"]
    if args.transport:
        net["transport"] = args.transport
    if args.dtype:
        net["smashed_dtype"] = args.dtype
    if args.packet_size:
        net["packet_size_bytes"] = args.packet_size
    ensure_output_dirs(cfg)
    m = cfg["mission"]
    n_drones = args.drones or m["n_drones"]
    k = args.sources or m["n_sources"]
    transport, dtype, psize = net["transport"], net["smashed_dtype"], net["packet_size_bytes"]
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{transport}"
    logs = cfg["paths"]["logs"]
    if getattr(args, "demo", False):
        logs = os.path.join(cfg["paths"]["outputs"], "demo")
        os.makedirs(logs, exist_ok=True)
    state_path = os.path.join(logs, "swarm_state.json")
    resume = args.resume or m["resume_state"]
    state = SwarmState.load(state_path, cfg) if resume and os.path.exists(state_path) else SwarmState.fresh(n_drones, cfg)
    bs_pos = tuple(cfg["swarm"]["base_station_pos"])
    positions = state.positions()
    sources = m["sources"] or sorted(positions, key=lambda n: -math.dist(positions[n], bs_pos))[:k]
    images = pick_images(cfg, len(sources))

    print("=" * 96)
    print(f" PHASE 3 MISSION {run_id} | {n_drones} drones | {len(sources)} sources | {transport.upper()} | "
          f"packet {psize} B (14 B header) | {dtype} | state {'resumed' if resume else 'fresh'}")
    print("=" * 96)
    res = execute_mission(cfg, state, sources, images, run_id)
    state.save(state_path)
    append_rows(os.path.join(logs, "mission_log.csv"), MISSION_COLUMNS, res["mission_rows"])
    append_rows(os.path.join(logs, "hop_log.csv"), HOP_COLUMNS, res["hop_rows"])
    print(f"\nBase Station exit code: {res['bs_rc']} | rows written to {os.path.join(logs, 'mission_log.csv')} "
          f"and hop_log.csv | state saved to {state_path}")
    print_summary(res["mission_rows"])
    print("MISSION " + ("COMPLETED" if res["ok"] else "FAILED") + f"  (run_id {run_id})")
    return (0 if res["ok"] else 1), run_id


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--drones", type=int)
    ap.add_argument("--sources", type=int)
    ap.add_argument("--transport", choices=["tcp", "udp"])
    ap.add_argument("--dtype", choices=["float32", "float16", "int8"])
    ap.add_argument("--packet-size", type=int)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--demo", action="store_true",
                    help="write mission_log.csv, hop_log.csv, swarm_state.json to outputs/demo/ (not outputs/logs/)")
    rc, _ = run(ap.parse_args(argv))
    return rc


if __name__ == "__main__":
    sys.exit(main())
