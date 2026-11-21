"""
experiments/run_training.py   (Phase 4: real asynchronous / synchronous split learning on DOTA v1.5)

Processes per run:   Base Station trainer (hasl.training.server)
                     3 training drones, one per tier, each its own process (hasl.training.drone_worker)
                     relay host: forwarding-only Nodes for the other 12 drones (hasl.training.relay_host)
This orchestrator only prepares routes / data shards, starts the processes, and afterwards joins all
logs, replays the MODELED timeline and evaluates on the val subset.

Usage:
    python -m experiments.run_training --pilot              # 20 async updates, timing + predicted total
    python -m experiments.run_training --mode sync
    python -m experiments.run_training --mode async --gamma 1
    python -m experiments.run_training --all                # pilot -> (if < time_limit_h) 3 runs + eval + figures
    python -m experiments.run_training --mode sync --sync-per-drone-steps   # sync-240 fair control
    python -m experiments.run_training --reference          # untrained / chance-level eval rows
    python -m experiments.run_training --mode async --gamma 1 --straggler   # Weak drone sleeps its MODELED air delay
    python -m experiments.run_training --sync-straggler-replay              # sync under the straggler: time MODELED
"""

import argparse
import csv
import json
import math
import os
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime

import numpy as np

from hasl.config import PROJECT_ROOT, ensure_output_dirs, load_config
from hasl.data.dota_multilabel import is_resized, load_uint8, make_subsets, read_multihot, to_tensor_batch
from hasl.network.channel import air_delay_s
from hasl.network.node import BS
from hasl.swarm.routing import pso_route
from hasl.swarm.state import SwarmState
from hasl.training.core import replay_async, replay_sync
from hasl.training.procs import READY

CLASSES = ["plane", "ship", "storage-tank", "baseball-diamond", "tennis-court", "basketball-court",
           "ground-track-field", "harbor", "bridge", "large-vehicle", "small-vehicle", "helicopter",
           "roundabout", "soccer-ball-field", "swimming-pool", "container-crane"]

TRAIN_COLUMNS = [
    "run_id", "mode", "gamma", "update_idx", "round", "server_version_before", "drone", "tier", "cut", "batch_size",
    "images_seen_total", "tau_MEASURED", "alpha_MODELED", "loss_MEASURED", "weighted_loss_MEASURED",
    "t_client_fwd_s_MEASURED", "t_server_s_MEASURED", "t_client_bwd_s_MEASURED", "t_queue_wait_s_MEASURED",
    "t_smashed_transfer_s_MEASURED", "t_grad_transfer_s_MEASURED", "t_update_total_s_MEASURED", "wall_clock_s_MEASURED",
    "smashed_bytes_MEASURED", "grad_bytes_MEASURED", "packets_fwd_MEASURED", "packets_back_MEASURED",
    "retransmissions_fwd_MEASURED", "retransmissions_back_MEASURED",
    "air_delay_fwd_s_MODELED", "air_delay_back_s_MODELED",
    "energy_drone_J_MODELED", "energy_relays_J_MODELED", "battery_pct_drone_MODELED",
]
ROUND_COLUMNS = ["run_id", "round", "round_time_s_MEASURED", "server_s_MEASURED", "slowest_drone", "images_seen_total"]
EVAL_COLUMNS = ["run_id", "mode", "gamma", "drone", "tier", "cut", "subset", "n_images", "images_seen_train",
                "wall_clock_s_MEASURED", "micro_f1_MEASURED", "macro_f1_MEASURED", "mAP_MEASURED"] + \
               [f"ap_{c}_MEASURED" for c in CLASSES] + ["classes_excluded"]
TIMELINE_COLUMNS = ["run_id", "mode", "gamma", "clock", "step", "images_seen", "t_s"]
SUMMARY_COLUMNS = ["run_id", "mode", "gamma", "images", "server_steps", "startup_s_MEASURED",
                   "time_to_images_s_MEASURED", "time_to_images_s_MODELED", "final_loss_mean_last20_MEASURED",
                   "tau_mean_MEASURED", "tau_max_MEASURED", "updates_per_drone_MEASURED", "updates_per_drone_MODELED"]


# ============================================================================ preparation
def prepare(cfg):
    """One drone per tier (farthest from the BS -> multi-hop), PSO routes, shards, relay list."""
    t = cfg["training"]
    state = SwarmState.fresh(cfg["mission"]["n_drones"], cfg)
    pos, tiers = state.positions(), state.tiers()
    bs = tuple(cfg["swarm"]["base_station_pos"])
    if t["drones"]:
        names = t["drones"]
    else:
        names = [max((n for n in pos if tiers[n] == tier), key=lambda n: math.dist(pos[n], bs))
                 for tier in ("Weak", "Medium", "Strong")]
    sub = make_subsets(cfg, len(names))
    coords = dict(pos, **{BS: bs})
    drones = []
    for name, shard in zip(names, sub["shards"]):
        r = pso_route(name, pos, state.snapshot_pct(), bs, cfg)
        if not r.feasible:
            raise RuntimeError(f"{name}: no route")
        tier = tiers[name]
        drones.append({"name": name, "tier": tier, "cut": cfg["tiers"][tier]["vit_blocks"],
                       "threads": cfg["tiers"][tier]["torch_threads"], "route": r.route,
                       "hops": [math.dist(coords[a], coords[b]) for a, b in zip(r.route[:-1], r.route[1:])],
                       "shard": [list(x) for x in shard]})
    return {"drones": drones, "val": sub["val"], "relay_names": [n for n in pos if n not in names],
            "n_drones": len(pos)}


# ============================================================================ processes
def _launch(args, prefix, ready_evt, procs):
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    p = subprocess.Popen([sys.executable, "-m", *args], cwd=PROJECT_ROOT, env=env, stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")

    def pump():
        for line in p.stdout:
            line = line.rstrip("\n")
            if line.strip() == READY:
                ready_evt.set()
            elif "HF Hub" not in line:
                print(f"{prefix} {line}", flush=True)

    threading.Thread(target=pump, daemon=True).start()
    procs.append(p)
    return p


SMASHED_FLOATS_PER_IMAGE = 197 * 768    # ViT-B/16 at 224 px: 196 patches + CLS token, 768 dims (float32)


def straggler_spec(cfg, prep):
    """The straggler (training.straggler.tier) sleeps its own MODELED air delay for ONE batch message along
    its PSO route, no-loss estimate: sum over hops of (packets x packet_size x 8 bits) / bitrate + d / c.
    The gradient message back has the same size, so the same value is used after the gradient arrives."""
    from hasl.network.protocol import n_packets
    tier = cfg["training"]["straggler"]["tier"]
    d = next(x for x in prep["drones"] if x["tier"] == tier)
    psize = cfg["network"]["packet_size_bytes"]
    nbytes = cfg["training"]["batch_size"] * SMASHED_FLOATS_PER_IMAGE * 4
    bits = n_packets(nbytes, psize) * psize * 8
    per_hop = [air_delay_s(bits, h, cfg["radio"]["bitrate_bps"]) for h in d["hops"]]
    return {"drone": d["name"], "tier": tier, "payload_bytes": nbytes, "bits_per_hop": bits,
            "hops_m": d["hops"], "sleep_fwd_s": sum(per_hop), "sleep_back_s": sum(per_hop),
            "label": "emulated air delay (sleep of MODELED value), " + d["name"] + " only"}


def execute_run(cfg, prep, mode, gamma, n_images, tag, sync_steps="one", straggler=None):
    t = cfg["training"]
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{tag}"
    out_dir = os.path.join(cfg["paths"]["outputs"], "runs", run_id)
    ckpt_dir = os.path.join(PROJECT_ROOT, "checkpoints", "phase4")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)
    B, nd = t["batch_size"], len(prep["drones"])
    spec = {"run_id": run_id, "mode": mode, "gamma": gamma, "n_drones": prep["n_drones"], "drones": prep["drones"],
            "relay_names": prep["relay_names"], "out_dir": out_dir, "ckpt_dir": ckpt_dir,
            "n_updates": n_images // B, "n_rounds": n_images // (B * nd), "sync_steps": sync_steps,
            "straggler": straggler}
    spec_path = os.path.join(out_dir, "spec.json")
    with open(spec_path, "w", encoding="utf-8") as f:
        json.dump(spec, f)
    print(f"\n=== RUN {run_id}: {mode}" + (f", gamma {gamma}" if mode == "async" else f", {sync_steps} step(s) per round") +
          f", {n_images} images ({spec['n_updates'] if mode == 'async' else spec['n_rounds']} "
          f"{'updates' if mode == 'async' else 'rounds'}) ===", flush=True)

    procs, evts = [], {}
    t_launch = time.time()
    try:
        evts["relays"] = threading.Event()
        relay = _launch(["hasl.training.relay_host", spec_path], "[relays]", evts["relays"], procs)
        evts["bs"] = threading.Event()
        bs = _launch(["hasl.training.server", spec_path], "[BS]    ", evts["bs"], procs)
        drones = {}
        for d in prep["drones"]:
            evts[d["name"]] = threading.Event()
            drones[d["name"]] = _launch(["hasl.training.drone_worker", spec_path, d["name"]],
                                        f"[{d['name']}]", evts[d["name"]], procs)
        deadline = time.time() + t["start_timeout_s"]
        for k, e in evts.items():
            if not e.wait(max(1, deadline - time.time())):
                raise RuntimeError(f"{k} not ready within {t['start_timeout_s']} s")
        t_go = time.time()
        for p in [bs] + list(drones.values()):
            p.stdin.write("GO\n")
            p.stdin.flush()
        bs_rc = bs.wait(timeout=t["update_timeout_s"] * 4 + 7200)
        dr_rc = {n: p.wait(timeout=600) for n, p in drones.items()}
        relay.stdin.write("STOP\n")
        relay.stdin.flush()
        relay_rc = relay.wait(timeout=120)
        t_end = time.time()
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
    if bs_rc != 0 or relay_rc != 0 or any(dr_rc.values()):
        raise RuntimeError(f"process failed: BS {bs_rc}, relays {relay_rc}, drones {dr_rc}")
    load = lambda n: json.load(open(os.path.join(out_dir, n), encoding="utf-8"))  # noqa: E731
    return {"spec": spec, "server": load("server.json"), "relays": load("relays.json"),
            "drones": {d["name"]: load(f"{d['name']}.json") for d in prep["drones"]},
            "t_launch": t_launch, "t_go": t_go, "t_end": t_end}


# ============================================================================ joining logs
def analyse(cfg, run):
    spec, srv, B = run["spec"], run["server"], cfg["training"]["batch_size"]
    rate = cfg["radio"]["bitrate_bps"]
    dinfo = {d["name"]: d for d in spec["drones"]}
    drow = {(n, r["batch_idx"]): r for n, dj in run["drones"].items() for r in dj["rows"]}
    bsrec, relrec = srv["records"], run["relays"]["records"]

    def rec(node, msg):
        if node == BS:
            return bsrec[str(msg)]
        if node in run["drones"]:
            return run["drones"][node]["records"][str(msg)]
        return relrec[node][str(msg)]

    def path_stats(route, hops, msg):
        recs = [rec(n, msg) for n in route]
        senders = recs[:-1]
        air = sum(air_delay_s(s["hop_bits_tx"], d, rate) for s, d in zip(senders, hops))
        energy_relays = sum(r["energy_tx_j"] + r["energy_rx_j"] for r in recs[1:-1])
        return recs, air, sum(s["retransmissions"] for s in senders), energy_relays

    rows, per_drone = [], {n: [] for n in dinfo}
    for i, u in enumerate(srv["rows"]):
        n, d = u["drone"], dinfo[u["drone"]]
        dr = drow[(n, u["batch_idx"])]
        fwd, air_f, retx_f, e_rel_f = path_stats(d["route"], d["hops"], u["msg_fwd"])
        back_route = list(reversed(d["route"]))
        bck, air_b, retx_b, e_rel_b = path_stats(back_route, list(reversed(d["hops"])), u["msg_back"])
        src_f, bs_f, bs_g, dst_g = fwd[0], fwd[-1], bck[0], bck[-1]
        e_drone = sum(r[k] for r in (src_f, dst_g) for k in ("energy_compute_j", "energy_tx_j", "energy_rx_j"))
        rows.append({
            "run_id": spec["run_id"], "mode": spec["mode"], "gamma": spec["gamma"], "update_idx": i,
            "round": u.get("round", ""), "server_version_before": u["version_before"], "drone": n, "tier": d["tier"],
            "cut": d["cut"], "batch_size": B, "images_seen_total": (i + 1) * B,
            "tau_MEASURED": u["tau"], "alpha_MODELED": f"{u['alpha']:.4f}", "loss_MEASURED": f"{u['loss']:.6f}",
            "weighted_loss_MEASURED": f"{u['weighted_loss']:.6f}",
            "t_client_fwd_s_MEASURED": f"{dr['t_client_fwd_s']:.4f}", "t_server_s_MEASURED": f"{u['t_server_s']:.4f}",
            "t_client_bwd_s_MEASURED": f"{dr['t_client_bwd_s']:.4f}", "t_queue_wait_s_MEASURED": f"{u['queue_wait_s']:.4f}",
            "t_smashed_transfer_s_MEASURED": f"{bs_f['t_rx_done'] - src_f['t_tx_start']:.4f}",
            "t_grad_transfer_s_MEASURED": f"{dst_g['t_rx_done'] - bs_g['t_tx_start']:.4f}",
            "t_update_total_s_MEASURED": f"{dr['t_grad_received'] + dr['t_client_bwd_s'] - dr['t_start']:.4f}",
            "wall_clock_s_MEASURED": f"{u['t_reply_sent'] - run['t_go']:.3f}",
            "smashed_bytes_MEASURED": u["smashed_bytes"], "grad_bytes_MEASURED": u["grad_bytes"],
            "packets_fwd_MEASURED": src_f["packets_tx"], "packets_back_MEASURED": bs_g["packets_tx"],
            "retransmissions_fwd_MEASURED": retx_f, "retransmissions_back_MEASURED": retx_b,
            "air_delay_fwd_s_MODELED": f"{air_f:.4f}", "air_delay_back_s_MODELED": f"{air_b:.4f}",
            "energy_drone_J_MODELED": f"{e_drone:.4f}", "energy_relays_J_MODELED": f"{e_rel_f + e_rel_b:.4f}",
            "battery_pct_drone_MODELED": f"{dst_g['battery_end_pct']:.5f}",
        })
        per_drone[n].append({"batch_idx": u["batch_idx"], "fwd": dr["t_client_fwd_s"], "bwd": dr["t_client_bwd_s"],
                             "server": u["t_server_s"], "air_fwd": air_f, "air_back": air_b, "round": u.get("round")})
    return rows, per_drone


def timelines(cfg, run, rows, per_drone):
    spec, srv, B = run["spec"], run["server"], cfg["training"]["batch_size"]
    nd = len(spec["drones"])
    meas = [(int(r["images_seen_total"]), float(r["wall_clock_s_MEASURED"])) for r in rows]
    if spec["mode"] == "async":
        for s in per_drone.values():
            s.sort(key=lambda x: x["batch_idx"])
        done = replay_async(per_drone, len(rows))
        model = [((i + 1) * B, tt) for i, (tt, _) in enumerate(done)]
        upd_model = {n: sum(1 for _, d in done if d == n) for n in per_drone}
    else:
        rounds = []
        for rr in srv["rounds"]:
            r = rr["round"]
            rounds.append({"server": rr["server_s"], "drones": {n: next(x for x in s if x["round"] == r)
                                                                for n, s in per_drone.items()}})
        ends = replay_sync(rounds)
        model = [((i + 1) * B * nd, tt) for i, tt in enumerate(ends)]
        meas = [(int(r["images_seen_total"]), float(r["wall_clock_s_MEASURED"])) for r in rows][nd - 1::nd]
        upd_model = {n: len(rounds) for n in per_drone}
    out = []
    for clock, seq in (("MEASURED", meas), ("MODELED", model)):
        for i, (img, tt) in enumerate(seq):
            out.append({"run_id": spec["run_id"], "mode": spec["mode"], "gamma": spec["gamma"], "clock": clock,
                        "step": i, "images_seen": img, "t_s": f"{tt:.3f}"})
    return out, meas[-1][1], model[-1][1], upd_model


# ============================================================================ evaluation
_VAL_CACHE = {}


def evaluate(cfg, prep, run, images_seen):
    import torch
    from hasl.training.metrics import multilabel_metrics
    from hasl.training.model_parts import eval_model
    t = cfg["training"]
    if "x" not in _VAL_CACHE:
        _VAL_CACHE["x"] = np.stack([load_uint8(p) for p, _, _ in prep["val"]])
        _VAL_CACHE["y"] = np.stack([read_multihot(lab) for _, lab, _ in prep["val"]])
        _VAL_CACHE["resized"] = np.array([is_resized(n) for _, _, n in prep["val"]])
    X, Y, R = _VAL_CACHE["x"], _VAL_CACHE["y"], _VAL_CACHE["resized"]
    server_sd = torch.load(run["server"]["checkpoint"])
    spec, out = run["spec"], []
    for d in spec["drones"]:
        m = eval_model(cfg, server_sd, torch.load(run["drones"][d["name"]]["checkpoint"]))
        t0 = time.perf_counter()
        scores = []
        with torch.no_grad():
            for i in range(0, len(X), t["eval_batch"]):
                scores.append(torch.sigmoid(m(to_tensor_batch(X[i:i + t["eval_batch"]]))).numpy())
        dt = time.perf_counter() - t0
        S = np.concatenate(scores)
        del m
        for subset, mask in (("all", np.ones(len(Y), bool)), ("tiles", ~R), ("resized", R)):
            met = multilabel_metrics(Y[mask], S[mask], t["threshold"])
            row = {"run_id": spec["run_id"], "mode": spec["mode"], "gamma": spec["gamma"], "drone": d["name"],
                   "tier": d["tier"], "cut": d["cut"], "subset": subset, "n_images": int(mask.sum()),
                   "images_seen_train": images_seen, "wall_clock_s_MEASURED": f"{dt:.2f}",
                   "micro_f1_MEASURED": f"{met['micro_f1']:.4f}", "macro_f1_MEASURED": f"{met['macro_f1']:.4f}",
                   "mAP_MEASURED": f"{met['mAP']:.4f}",
                   "classes_excluded": ";".join(CLASSES[c] for c in met["excluded"])}
            for c, name in enumerate(CLASSES):
                row[f"ap_{name}_MEASURED"] = f"{met['ap'][c]:.4f}" if c in met["ap"] else ""
            out.append(row)
        print(f"  eval {spec['run_id']} {d['name']} ({d['tier']}): micro-F1 {out[-3]['micro_f1_MEASURED']}, "
              f"macro-F1 {out[-3]['macro_f1_MEASURED']}, mAP {out[-3]['mAP_MEASURED']} ({dt:.0f} s)", flush=True)
    return out


def eval_speed(cfg, prep, n=32):
    """MEASURED seconds per val image for the full model (used only for the time prediction)."""
    import torch
    from hasl.training.model_parts import base_model
    m = base_model(cfg).eval()
    X = to_tensor_batch(np.stack([load_uint8(p) for p, _, _ in prep["val"][:n]]))
    with torch.no_grad():
        m(X[:4])
        t0 = time.perf_counter()
        m(X)
    return (time.perf_counter() - t0) / n


def reference_eval(cfg, prep):
    """Reference rows on the same val images (evaluation only):
    * untrained : pretrained ViT-B/16 + the new seeded 16-class head, NO training. Nothing tier-specific is
                  trained, so the model is IDENTICAL for every tier: evaluated once, one row per tier.
    * prevalence: every image gets the same scores = class frequencies in the 1,800-image training subset
                  (chance level: the AP of a constant score equals the class's positive rate)."""
    import torch
    from hasl.training.metrics import multilabel_metrics
    from hasl.training.model_parts import base_model
    t = cfg["training"]
    X = np.stack([load_uint8(p) for p, _, _ in prep["val"]])
    Y = np.stack([read_multihot(lab) for _, lab, _ in prep["val"]])
    R = np.array([is_resized(n) for _, _, n in prep["val"]])
    m = base_model(cfg, fresh_copy=True).eval()
    t0 = time.perf_counter()
    with torch.no_grad():
        S_untrained = np.concatenate([torch.sigmoid(m(to_tensor_batch(X[i:i + t["eval_batch"]]))).numpy()
                                      for i in range(0, len(X), t["eval_batch"])])
    dt = time.perf_counter() - t0
    train = [x for d in prep["drones"] for x in d["shard"]]
    prev = np.stack([read_multihot(lab) for _, lab, _ in train]).mean(axis=0)
    S_prev = np.tile(prev, (len(Y), 1))
    out = []
    for name, S, secs in (("reference_untrained", S_untrained, dt), ("reference_prevalence", S_prev, 0.0)):
        for d in prep["drones"]:
            for subset, mask in (("all", np.ones(len(Y), bool)), ("tiles", ~R), ("resized", R)):
                met = multilabel_metrics(Y[mask], S[mask], t["threshold"])
                row = {"run_id": name, "mode": "reference", "gamma": "", "drone": d["name"], "tier": d["tier"],
                       "cut": d["cut"], "subset": subset, "n_images": int(mask.sum()), "images_seen_train": 0,
                       "wall_clock_s_MEASURED": f"{secs:.2f}", "micro_f1_MEASURED": f"{met['micro_f1']:.4f}",
                       "macro_f1_MEASURED": f"{met['macro_f1']:.4f}", "mAP_MEASURED": f"{met['mAP']:.4f}",
                       "classes_excluded": ";".join(CLASSES[c] for c in met["excluded"])}
                for c, cname in enumerate(CLASSES):
                    row[f"ap_{cname}_MEASURED"] = f"{met['ap'][c]:.4f}" if c in met["ap"] else ""
                out.append(row)
        a = [r for r in out if r["run_id"] == name and r["subset"] == "all"][0]
        print(f"  {name}: micro-F1 {a['micro_f1_MEASURED']}, macro-F1 {a['macro_f1_MEASURED']}, mAP {a['mAP_MEASURED']}")
    print("  training-subset class frequencies:", {CLASSES[c]: round(float(v), 3) for c, v in enumerate(prev)})
    return out

# ============================================================================ straggler scenario (item 3)
STRAGGLER_COLUMNS = [
    "run_id", "mode", "gamma", "drone", "tier", "is_straggler", "updates_MEASURED", "updates_MODELED",
    "tau_mean_MEASURED", "tau_median_MEASURED", "tau_max_MEASURED", "alpha_mean_MODELED", "alpha_min_MODELED",
    "emulated_air_sleep_s_per_update_MEASURED", "time_to_images_s_MEASURED", "time_to_images_s_MODELED",
    "time_to_images_s_MODELED_STRAGGLER_CLOCK", "micro_f1_MEASURED", "macro_f1_MEASURED", "mAP_MEASURED",
    "accuracy_from_run", "note"]


def _tier_rows(rows, n):
    return [r for r in rows if r["drone"] == n]


def straggler_async_rows(cfg, run, rows, summary, evals):
    """Per-tier table for one measured async straggler run."""
    spec, strag = run["spec"], run["spec"]["straggler"]
    upd_mod = json.loads(summary["updates_per_drone_MODELED"])
    out = []
    for d in spec["drones"]:
        n, mine = d["name"], _tier_rows(rows, d["name"])
        taus, alphas = [int(r["tau_MEASURED"]) for r in mine], [float(r["alpha_MODELED"]) for r in mine]
        dr = run["drones"][n]["rows"]
        sleep = statistics.mean(r.get("sleep_fwd_s", 0) + r.get("sleep_back_s", 0) for r in dr) if dr else 0.0
        ev = next(e for e in evals if e["drone"] == n and e["subset"] == "all")
        out.append({"run_id": spec["run_id"], "mode": "async", "gamma": spec["gamma"], "drone": n, "tier": d["tier"],
                    "is_straggler": n == strag["drone"], "updates_MEASURED": len(mine), "updates_MODELED": upd_mod[n],
                    "tau_mean_MEASURED": f"{statistics.mean(taus):.3f}", "tau_median_MEASURED": statistics.median(taus),
                    "tau_max_MEASURED": max(taus), "alpha_mean_MODELED": f"{statistics.mean(alphas):.4f}",
                    "alpha_min_MODELED": f"{min(alphas):.4f}", "emulated_air_sleep_s_per_update_MEASURED": f"{sleep:.3f}",
                    "time_to_images_s_MEASURED": summary["time_to_images_s_MEASURED"],
                    "time_to_images_s_MODELED": summary["time_to_images_s_MODELED"],
                    "time_to_images_s_MODELED_STRAGGLER_CLOCK": "",
                    "micro_f1_MEASURED": ev["micro_f1_MEASURED"], "macro_f1_MEASURED": ev["macro_f1_MEASURED"],
                    "mAP_MEASURED": ev["mAP_MEASURED"], "accuracy_from_run": spec["run_id"],
                    "note": strag["label"] if n == strag["drone"] else "no sleep"})
    return out


def sync_straggler_replay(cfg, logs, sync_run, strag_drone, sleep_fwd, sleep_back):
    """MODELED replay of sync under the straggler, from the MEASURED per-round timings of the sync-240 run.
    Sync's updates (and hence its accuracy) do not depend on timing - the barrier fixes the order - so only
    the time is modeled. Two clocks:
      MODELED_STRAGGLER_CLOCK : measured fwd / bwd / server / loopback transfer of sync-240, plus the straggler's
                                MEASURED emulated-air sleep (comparable with the async straggler MEASURED clock)
      MODELED                 : measured compute + MODELED air delay for every drone (as all other runs)
    Also returns the calibration: the straggler-clock replay with zero sleep vs sync-240's MEASURED time."""
    rows = [r for r in _read_csv(os.path.join(logs, "training_log.csv")) if r["run_id"] == sync_run]
    if not rows:
        raise RuntimeError(f"no training_log rows for {sync_run}")

    def rounds(kind, sf, sb):
        out = {}
        for r in rows:
            rd = out.setdefault(int(r["round"]), {"server": float(r["t_server_s_MEASURED"]), "drones": {}})
            if kind == "clock":
                af, ab = float(r["t_smashed_transfer_s_MEASURED"]), float(r["t_grad_transfer_s_MEASURED"])
                if r["drone"] == strag_drone:
                    af, ab = af + sf, ab + sb
            else:
                af, ab = float(r["air_delay_fwd_s_MODELED"]), float(r["air_delay_back_s_MODELED"])
            rd["drones"][r["drone"]] = {"fwd": float(r["t_client_fwd_s_MEASURED"]), "bwd": float(r["t_client_bwd_s_MEASURED"]),
                                        "air_fwd": af, "air_back": ab}
        return [out[k] for k in sorted(out)]

    clock = replay_sync(rounds("clock", sleep_fwd, sleep_back))
    calib = replay_sync(rounds("clock", 0.0, 0.0))
    full = replay_sync(rounds("model", 0, 0))
    meas = max(float(r["wall_clock_s_MEASURED"]) for r in rows)
    return {"rows": rows, "clock": clock, "calibration": calib[-1], "measured": meas, "modeled": full}


def _read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def run_sync_straggler_replay(cfg):
    """Reads the latest sync240 run and the latest async straggler runs from the logs; writes the sync replay
    timeline and its per-tier rows to straggler_summary.csv."""
    logs, B = cfg["paths"]["logs"], cfg["training"]["batch_size"]
    summ = _read_csv(os.path.join(logs, "training_summary.csv"))
    sync_run = [r["run_id"] for r in summ if r["run_id"].endswith("_sync240")][-1]
    strag = [r for r in _read_csv(os.path.join(logs, "straggler_summary.csv"))
             if r["mode"] == "async" and r["is_straggler"] == "True"]
    if not strag:
        raise RuntimeError("run the async straggler runs first")
    sleep = statistics.mean(float(r["emulated_air_sleep_s_per_update_MEASURED"]) for r in strag)
    drone = strag[-1]["drone"]
    rep = sync_straggler_replay(cfg, logs, sync_run, drone, sleep / 2, sleep / 2)
    nd = len({r["drone"] for r in rep["rows"]})
    run_id = sync_run + "_straggler_replay"
    tl = []
    for clock, seq in (("MODELED_STRAGGLER_CLOCK", rep["clock"]), ("MODELED", rep["modeled"])):
        tl += [{"run_id": run_id, "mode": "sync", "gamma": 0.0, "clock": clock, "step": i,
                "images_seen": (i + 1) * B * nd, "t_s": f"{t:.3f}"} for i, t in enumerate(seq)]
    append_csv(os.path.join(logs, "training_timeline.csv"), TIMELINE_COLUMNS, tl)
    ev = [e for e in _read_csv(os.path.join(logs, "eval_results.csv")) if e["run_id"] == sync_run and e["subset"] == "all"]
    out = []
    for n in sorted({r["drone"] for r in rep["rows"]}, key=lambda x: int(x.split("_")[1])):
        mine = _tier_rows(rep["rows"], n)
        taus = [int(r["tau_MEASURED"]) for r in mine]
        e = next(x for x in ev if x["drone"] == n)
        out.append({"run_id": run_id, "mode": "sync", "gamma": 0.0, "drone": n, "tier": mine[0]["tier"],
                    "is_straggler": n == drone, "updates_MEASURED": "", "updates_MODELED": len(mine),
                    "tau_mean_MEASURED": f"{statistics.mean(taus):.3f}", "tau_median_MEASURED": statistics.median(taus),
                    "tau_max_MEASURED": max(taus), "alpha_mean_MODELED": "1.0000", "alpha_min_MODELED": "1.0000",
                    "emulated_air_sleep_s_per_update_MEASURED": f"{sleep:.3f}" if n == drone else "0.000",
                    "time_to_images_s_MEASURED": "", "time_to_images_s_MODELED": f"{rep['modeled'][-1]:.1f}",
                    "time_to_images_s_MODELED_STRAGGLER_CLOCK": f"{rep['clock'][-1]:.1f}",
                    "micro_f1_MEASURED": e["micro_f1_MEASURED"], "macro_f1_MEASURED": e["macro_f1_MEASURED"],
                    "mAP_MEASURED": e["mAP_MEASURED"], "accuracy_from_run": sync_run,
                    "note": "time MODELED (replay of sync-240 measured timings + straggler sleep); updates and accuracy "
                            "do not depend on timing under the barrier, so taken from " + sync_run})
    append_csv(os.path.join(logs, "straggler_summary.csv"), STRAGGLER_COLUMNS, out)
    print(f"  sync straggler replay from {sync_run}: straggler sleep {sleep:.2f} s per update (MEASURED mean)")
    print(f"  calibration: replay with zero sleep {rep['calibration']:.1f} s vs sync-240 MEASURED {rep['measured']:.1f} s "
          f"({100 * (rep['calibration'] / rep['measured'] - 1):+.1f} %)")
    print(f"  time to {len(rep['clock']) * B * nd} images: straggler clock {rep['clock'][-1]:.1f} s "
          f"({rep['clock'][-1] / 60:.1f} min), full MODELED {rep['modeled'][-1]:.1f} s ({rep['modeled'][-1] / 60:.1f} min)")
    return out, rep


# ============================================================================ output helpers
def append_csv(path, cols, rows):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        if new:
            w.writeheader()
        w.writerows(rows)


def finish_run(cfg, prep, run, do_eval=True):
    logs = cfg["paths"]["logs"]
    rows, per_drone = analyse(cfg, run)
    tl, t_meas, t_mod, upd_model = timelines(cfg, run, rows, per_drone)
    spec, srv = run["spec"], run["server"]
    taus = [int(r["tau_MEASURED"]) for r in rows]
    upd_meas = {n: sum(1 for r in rows if r["drone"] == n) for n in per_drone}
    summary = {"run_id": spec["run_id"], "mode": spec["mode"], "gamma": spec["gamma"],
               "images": rows[-1]["images_seen_total"], "server_steps": srv["final_version"],
               "startup_s_MEASURED": f"{run['t_go'] - run['t_launch']:.1f}",
               "time_to_images_s_MEASURED": f"{t_meas:.1f}", "time_to_images_s_MODELED": f"{t_mod:.1f}",
               "final_loss_mean_last20_MEASURED": f"{statistics.mean(float(r['loss_MEASURED']) for r in rows[-20:]):.4f}",
               "tau_mean_MEASURED": f"{statistics.mean(taus):.3f}", "tau_max_MEASURED": max(taus),
               "updates_per_drone_MEASURED": json.dumps(upd_meas), "updates_per_drone_MODELED": json.dumps(upd_model)}
    append_csv(os.path.join(logs, "training_log.csv"), TRAIN_COLUMNS, rows)
    append_csv(os.path.join(logs, "training_timeline.csv"), TIMELINE_COLUMNS, tl)
    if spec["mode"] == "sync":
        rr, prev = [], run["t_go"]
        for i, r in enumerate(srv["rounds"]):
            rr.append({"run_id": spec["run_id"], "round": r["round"], "round_time_s_MEASURED": f"{r['t_end'] - prev:.3f}",
                       "server_s_MEASURED": f"{r['server_s']:.3f}", "slowest_drone": r["slowest_drone"],
                       "images_seen_total": (i + 1) * cfg["training"]["batch_size"] * len(spec["drones"]),
                       **{f"wait_s_{n}_MEASURED": f"{w:.3f}" for n, w in r["wait_s"].items()}})
            prev = r["t_end"]
        cols = ROUND_COLUMNS + [f"wait_s_{d['name']}_MEASURED" for d in spec["drones"]]
        append_csv(os.path.join(logs, "sync_rounds.csv"), cols, rr)
    evals = evaluate(cfg, prep, run, rows[-1]["images_seen_total"]) if do_eval else []
    if evals:
        append_csv(os.path.join(logs, "eval_results.csv"), EVAL_COLUMNS, evals)
    append_csv(os.path.join(logs, "training_summary.csv"), SUMMARY_COLUMNS, [summary])
    # merged battery state: each drone's numbers come from the one process that owns it
    merged = {**run["relays"]["state"], **{k: v for dj in run["drones"].values() for k, v in dj["state"].items()}}
    with open(os.path.join(run["spec"]["out_dir"], "swarm_state_merged.json"), "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=1)
    print(f"  summary: {summary}", flush=True)
    return summary, rows, evals


# ============================================================================ main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["sync", "async"])
    ap.add_argument("--gamma", type=float, default=0.0)
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--no-eval", action="store_true")
    ap.add_argument("--sync-per-drone-steps", action="store_true",
                    help="sync barrier but one server step per drone batch (fair step-count control)")
    ap.add_argument("--reference", action="store_true", help="only write the untrained / prevalence eval rows")
    ap.add_argument("--straggler", action="store_true",
                    help="with --mode async: the training.straggler tier's drone sleeps its MODELED air delay")
    ap.add_argument("--sync-straggler-replay", action="store_true",
                    help="MODELED sync under the straggler, replayed from the sync-240 run (no training)")
    a = ap.parse_args(argv)
    cfg = load_config()
    ensure_output_dirs(cfg)
    t = cfg["training"]
    prep = prepare(cfg)
    print("Training drones: " + "; ".join(f"{d['name']} {d['tier']} cut {d['cut']} {d['threads']} thr route "
                                          f"{'->'.join(d['route'])}" for d in prep["drones"]), flush=True)
    n_img = t["images_per_run"]

    if a.reference:
        rows = reference_eval(cfg, prep)
        append_csv(os.path.join(cfg["paths"]["logs"], "eval_results.csv"), EVAL_COLUMNS, rows)
        return 0

    if a.sync_straggler_replay:
        run_sync_straggler_replay(cfg)
        return 0

    if a.straggler:
        if a.mode != "async" or a.no_eval:
            ap.error("--straggler needs --mode async (and evaluation)")
        strag = straggler_spec(cfg, prep)
        print(f"STRAGGLER: {strag['drone']} ({strag['tier']}), hops {[round(h, 1) for h in strag['hops_m']]} m, "
              f"{strag['payload_bytes']} B -> {strag['bits_per_hop']} bits per hop; sleep {strag['sleep_fwd_s']:.3f} s "
              f"fwd + {strag['sleep_back_s']:.3f} s back per update [{strag['label']}]", flush=True)
        run = execute_run(cfg, prep, "async", a.gamma, n_img, f"async_g{a.gamma:g}_straggler", straggler=strag)
        summary, rows, evals = finish_run(cfg, prep, run)
        out = straggler_async_rows(cfg, run, rows, summary, evals)
        append_csv(os.path.join(cfg["paths"]["logs"], "straggler_summary.csv"), STRAGGLER_COLUMNS, out)
        for r in out:
            print(f"  {r['drone']} {r['tier']}: updates {r['updates_MEASURED']}, tau mean {r['tau_mean_MEASURED']} "
                  f"max {r['tau_max_MEASURED']}, alpha mean {r['alpha_mean_MODELED']}, mAP {r['mAP_MEASURED']}", flush=True)
        return 0

    if a.pilot or a.all:
        pilot_imgs = t["pilot_updates"] * t["batch_size"]
        run = execute_run(cfg, prep, "async", 0.0, pilot_imgs, "pilot")
        rows, _ = analyse(cfg, run)
        per_update = (run["t_end"] - run["t_go"]) / len(rows)
        startup = run["t_go"] - run["t_launch"]
        s_img = eval_speed(cfg, prep)
        n_upd = n_img // t["batch_size"]
        pred_train = 3 * (startup + n_upd * per_update)
        pred_eval = 3 * len(prep["drones"]) * t["n_val"] * s_img
        pred = pred_train + pred_eval
        print("\n=== PILOT RESULT (MEASURED) ===")
        print(f"  {len(rows)} async updates in {run['t_end'] - run['t_go']:.1f} s -> {per_update:.2f} s per update "
              f"(median drone update time {statistics.median(float(r['t_update_total_s_MEASURED']) for r in rows):.2f} s)")
        print(f"  process start-up {startup:.1f} s; eval {s_img * 1000:.0f} ms per val image")
        print(f"  PREDICTED: training 3 x ({startup:.0f} s + {n_upd} x {per_update:.2f} s) = {pred_train / 60:.1f} min, "
              f"eval {pred_eval / 60:.1f} min, TOTAL {pred / 3600:.2f} h (limit {t['time_limit_h']} h)", flush=True)
        if not a.all:
            return 0
        if pred / 3600 > t["time_limit_h"]:
            print("STOP: predicted total exceeds the time limit. Propose a smaller budget before running.")
            return 3

    steps = "per_drone" if a.sync_per_drone_steps else "one"
    single_tag = (f"async_g{a.gamma:g}" if a.mode == "async" else ("sync240" if steps == "per_drone" else "sync"))
    plan = [("sync", 0.0, "sync"), ("async", 0.0, "async_g0"), ("async", 1.0, "async_g1")] if a.all else \
           [(a.mode, a.gamma, single_tag)]
    for mode, gamma, tag in plan:
        run = execute_run(cfg, prep, mode, gamma, n_img, tag, sync_steps=steps if mode == "sync" else "one")
        finish_run(cfg, prep, run, do_eval=not a.no_eval)
    if a.all:
        from experiments.phase4_figures import make_all
        for p in make_all(cfg):
            print("figure:", p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
