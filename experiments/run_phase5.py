"""
experiments/run_phase5.py   (Phase 5: scaling, baselines, routing stress test)

Every mission is a REAL Phase 3 mission (experiments.run_mission.execute_mission): Base Station process
with the real ViT, one Node with its own sockets per drone, real relaying, MODELED loss / air delay /
energy. Placement: swarm.placement (same 500 x 500 m area and 200 m range for every N, positions RE-DRAWN
from one seeded stream until every drone reaches the Base Station; the number of re-draws is logged).
Every drone is a source and sends ONE image per mission; batteries start fresh in every mission.

  python -m experiments.run_phase5 --pilot                 # one N=15 TCP mission, timed -> predicted total
  python -m experiments.run_phase5 --scaling  --seeds 42 43 44
  python -m experiments.run_phase5 --baselines --seeds 42 43 44
  python -m experiments.run_phase5 --stress
  python -m experiments.run_phase5 --all                   # pilot -> gate (5 seeds if <= 100 min, else 3)
                                                           #   -> scaling, baselines, stress, analysis

Outputs (outputs/logs/): phase5_missions.csv (one row per source message), phase5_hops.csv (one row per
node per message), phase5_nodes.csv (one row per drone per mission), routing_stress.csv.
"""

import argparse
import math
import os
import statistics
import sys
import time
from datetime import datetime

from hasl.config import ensure_output_dirs, load_config
from hasl.swarm.routing import dijkstra_route, pso_route
from hasl.swarm.state import SwarmState
from hasl.swarm.swarm import place_connected
from experiments.run_mission import (HOP_COLUMNS, MISSION_COLUMNS, PHASE5_EXTRA_COLUMNS, append_rows,
                                     execute_mission, pick_images)

META = ["experiment", "variant", "seed", "n_redraws"]
P5_MISSION_COLUMNS = META + MISSION_COLUMNS + PHASE5_EXTRA_COLUMNS
P5_HOP_COLUMNS = META + HOP_COLUMNS
P5_NODE_COLUMNS = META + [
    "run_id", "n_drones", "transport", "drone", "tier", "x_m", "y_m", "dist_to_bs_m_MODELED", "role",
    "times_relayed_MEASURED", "bytes_tx_MEASURED", "bytes_rx_MEASURED",
    "energy_compute_J_MODELED", "energy_tx_J_MODELED", "energy_rx_J_MODELED", "energy_total_J_MODELED",
    "battery_start_pct_MODELED", "battery_end_pct_MODELED", "battery_drop_pct_MODELED"]
STRESS_COLUMNS = [
    "n_drones", "seed", "n_redraws", "source", "pso_route", "pso_relays_MEASURED", "pso_distance_m_MODELED",
    "fitness_pso_MODELED", "pso_time_s_MEASURED", "pso_iterations_run_MEASURED", "dijkstra_route",
    "dijkstra_relays_MEASURED", "dijkstra_distance_m_MODELED", "fitness_dijkstra_MODELED",
    "dijkstra_time_s_MEASURED", "pso_minus_dijkstra_F", "pso_vs_dijkstra"]

# variant -> (route_mode, payload_kind, smashed_dtype)
BASELINES = {"direct": ("direct", "smashed", "float32"), "jpeg224": ("pso", "image_jpeg", "float32"),
             "raw224": ("pso", "image_raw", "float32"), "float16": ("pso", "smashed", "float16"),
             "int8": ("pso", "smashed", "int8")}


def mission_cfg(transport, dtype, seed):
    cfg = load_config()
    cfg["network"]["transport"] = transport
    cfg["network"]["smashed_dtype"] = dtype
    cfg["channel"]["seed"] = int(seed)
    return cfg


def already_done(logs, experiment, variant, n, transport, seed):
    """Resume support: a mission whose rows are already in phase5_missions.csv is not run again."""
    from experiments.phase5_analysis import read
    return any(r["experiment"] == experiment and r["variant"] == variant and r["n_drones"] == str(n)
               and r["transport"] == transport and r["seed"] == str(seed)
               for r in read(os.path.join(logs, "phase5_missions.csv")))


def one_mission(experiment, variant, n, transport, seed, route_mode="pso", payload_kind="smashed", dtype="float32"):
    cfg = mission_cfg(transport, dtype, seed)
    logs = cfg["paths"]["logs"]
    if experiment != "pilot" and already_done(logs, experiment, variant, n, transport, seed):
        print(f"  skip (already in phase5_missions.csv): {experiment} {variant} N={n} {transport} seed {seed}", flush=True)
        return True, 0.0
    swarm, redraws = place_connected(n, cfg, seed)
    state = SwarmState(swarm)
    sources = sorted(swarm, key=lambda s: int(s.split("_")[1]))
    images = pick_images(cfg, n)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + f"_p5_{experiment}_{variant}_n{n}_{transport}_s{seed}"
    t0 = time.time()
    res = execute_mission(cfg, state, sources, images, run_id, route_mode=route_mode, payload_kind=payload_kind,
                          verbose=False)
    wall = time.time() - t0
    meta = {"experiment": experiment, "variant": variant, "seed": seed, "n_redraws": redraws}
    mrows = [{**meta, **r} for r in res["mission_rows"]]
    hrows = [{**meta, **r} for r in res["hop_rows"]]
    relayed = {d: 0 for d in swarm}
    for route in res["routes"].values():
        for d in route[1:-1]:
            relayed[d] += 1
    btx = {d: 0 for d in swarm}
    brx = {d: 0 for d in swarm}
    for h in res["hop_rows"]:
        if h["node"] in btx:
            btx[h["node"]] += int(h["bytes_tx_MEASURED"]) + int(h["ack_bytes_tx_MEASURED"]) + int(h["ctrl_bytes_tx_MEASURED"])
            brx[h["node"]] += int(h["bytes_rx_MEASURED"]) + int(h["ack_bytes_rx_MEASURED"]) + int(h["ctrl_bytes_rx_MEASURED"])
    bs = cfg["swarm"]["base_station_pos"]
    nrows = []
    for d in sources:
        dr, bd = state.drones[d], state.breakdown[d]
        nrows.append({**meta, "run_id": run_id, "n_drones": n, "transport": transport, "drone": d, "tier": dr.tier,
                      "x_m": dr.pos[0], "y_m": dr.pos[1], "dist_to_bs_m_MODELED": f"{math.dist(dr.pos, bs):.2f}",
                      "role": "source+relay" if relayed[d] else "source only", "times_relayed_MEASURED": relayed[d],
                      "bytes_tx_MEASURED": btx[d], "bytes_rx_MEASURED": brx[d],
                      "energy_compute_J_MODELED": f"{bd['compute']:.6f}", "energy_tx_J_MODELED": f"{bd['tx']:.6f}",
                      "energy_rx_J_MODELED": f"{bd['rx']:.6f}",
                      "energy_total_J_MODELED": f"{bd['compute'] + bd['tx'] + bd['rx']:.6f}",
                      "battery_start_pct_MODELED": f"{dr.start_battery_pct:.6f}",
                      "battery_end_pct_MODELED": f"{dr.battery_pct:.6f}",
                      "battery_drop_pct_MODELED": f"{dr.start_battery_pct - dr.battery_pct:.6f}"})
    append_rows(os.path.join(logs, "phase5_missions.csv"), P5_MISSION_COLUMNS, mrows)
    append_rows(os.path.join(logs, "phase5_hops.csv"), P5_HOP_COLUMNS, hrows)
    append_rows(os.path.join(logs, "phase5_nodes.csv"), P5_NODE_COLUMNS, nrows)
    ok_rows = [r for r in res["mission_rows"] if not r["error"]]
    pdr = statistics.mean(float(r["packet_delivery_ratio_MEASURED"]) for r in ok_rows) if ok_rows else float("nan")
    print(f"  {run_id}: {'OK' if res['ok'] else 'FAILED ' + str(res['errors'])} | re-draws {redraws} | "
          f"{len(ok_rows)}/{n} delivered | mean PDR {pdr:.4f} | wall {wall:.1f} s", flush=True)
    return res["ok"], wall


def run_scaling(seeds, sizes):
    fails = 0
    for seed in seeds:
        for n in sizes:
            for tr in ("tcp", "udp"):
                ok, _ = one_mission("scaling", "pso_float32", n, tr, seed)
                fails += not ok
    return fails


def run_baselines(seeds, n=15):
    fails = 0
    for seed in seeds:
        for variant, (rm, pk, dt) in BASELINES.items():
            ok, _ = one_mission("baseline", variant, n, "tcp", seed, route_mode=rm, payload_kind=pk, dtype=dt)
            fails += not ok
    return fails


def run_stress(seeds, sizes, k=10):
    cfg = load_config()
    bs = tuple(cfg["swarm"]["base_station_pos"])
    rows = []
    for n in sizes:
        for seed in seeds:
            swarm, redraws = place_connected(n, cfg, seed)
            pos = {d: s.pos for d, s in swarm.items()}
            bat = {d: s.battery_pct for d, s in swarm.items()}
            sources = sorted(pos, key=lambda d: -math.dist(pos[d], bs))[:k]
            for src in sources:
                p = pso_route(src, pos, bat, bs, cfg)
                d = dijkstra_route(src, pos, bat, bs, cfg)
                diff = p.fitness - d.fitness
                rows.append({"n_drones": n, "seed": seed, "n_redraws": redraws, "source": src,
                             "pso_route": "->".join(p.route), "pso_relays_MEASURED": p.relays,
                             "pso_distance_m_MODELED": f"{p.distance_m:.2f}", "fitness_pso_MODELED": f"{p.fitness:.4f}",
                             "pso_time_s_MEASURED": f"{p.time_s:.5f}", "pso_iterations_run_MEASURED": p.iterations_run,
                             "dijkstra_route": "->".join(d.route), "dijkstra_relays_MEASURED": d.relays,
                             "dijkstra_distance_m_MODELED": f"{d.distance_m:.2f}",
                             "fitness_dijkstra_MODELED": f"{d.fitness:.4f}", "dijkstra_time_s_MEASURED": f"{d.time_s:.6f}",
                             "pso_minus_dijkstra_F": f"{diff:.4f}",
                             "pso_vs_dijkstra": "better" if diff < -1e-9 else ("equal" if abs(diff) <= 1e-9 else "worse")})
            sel = [r for r in rows if r["n_drones"] == n and r["seed"] == seed]
            print(f"  stress N={n} seed {seed}: re-draws {redraws}, PSO better/equal/worse "
                  f"{sum(r['pso_vs_dijkstra'] == 'better' for r in sel)}/{sum(r['pso_vs_dijkstra'] == 'equal' for r in sel)}/"
                  f"{sum(r['pso_vs_dijkstra'] == 'worse' for r in sel)}, PSO median "
                  f"{statistics.median(float(r['pso_time_s_MEASURED']) for r in sel):.3f} s", flush=True)
    append_rows(os.path.join(cfg["paths"]["logs"], "routing_stress.csv"), STRESS_COLUMNS, rows)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--scaling", action="store_true")
    ap.add_argument("--baselines", action="store_true")
    ap.add_argument("--stress", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--gate-min", type=float, default=100.0, help="--all: 5 seeds if predicted <= this, else 3")
    a = ap.parse_args(argv)
    cfg = load_config()
    ensure_output_dirs(cfg)
    sizes, stress_sizes = cfg["swarm"]["scaling_sizes"], cfg["swarm"]["routing_stress_sizes"]
    seeds = a.seeds
    fails = 0

    if a.pilot or a.all:
        print("=== PILOT: one N=15 TCP mission (seed 42), timed ===", flush=True)
        ok, wall = one_mission("pilot", "pso_float32", 15, "tcp", 42)
        per_seed = 2 * len(sizes) + len(BASELINES)
        for k in (5, 3):
            pred = k * per_seed * wall / 60
            print(f"  PREDICTED with {k} seeds: {k} x {per_seed} missions x {wall:.1f} s = {pred:.0f} min "
                  f"(upper bound: smaller swarms are faster) + stress test", flush=True)
        if not a.all:
            return 0 if ok else 1
        if not ok:
            print("STOP: pilot mission failed.")
            return 1
        if 5 * per_seed * wall / 60 <= a.gate_min:
            seeds = [42, 43, 44, 45, 46]
        elif 3 * per_seed * wall / 60 <= 120:
            seeds = [42, 43, 44]
        else:
            print("STOP: even 3 seeds exceed 2 h. Propose a smaller plan before running.")
            return 3
        print(f"GATE: using seeds {seeds}", flush=True)

    t0 = time.time()
    if a.scaling or a.all:
        print(f"=== SCALING: N {sizes} x TCP/UDP x seeds {seeds} ===", flush=True)
        fails += run_scaling(seeds, sizes)
    if a.baselines or a.all:
        print(f"=== BASELINES at N=15, TCP, seeds {seeds}: {list(BASELINES)} (+ PSO float32 from scaling) ===", flush=True)
        fails += run_baselines(seeds)
    if a.stress or a.all:
        print(f"=== ROUTING STRESS: N {stress_sizes}, seeds {seeds}, 10 farthest sources ===", flush=True)
        run_stress(seeds, stress_sizes)
    if a.all:
        from experiments.phase5_analysis import analyse_all
        analyse_all(cfg)
    print(f"Phase 5 done in {(time.time() - t0) / 60:.1f} min, failed missions: {fails}", flush=True)
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
