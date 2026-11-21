"""
experiments/run_routing.py   (Phase 2: real PSO routing)

For every drone of the 15-drone swarm as SOURCE:
  * PSO route (hasl.swarm.routing.pso_route, seed from config)
  * Dijkstra shortest-distance route (baseline, same graph)
  * exhaustive search over all loop-free routes (true optimum of F, to check PSO)
  * PSO re-run with `robustness_seeds` different seeds (how often it reaches the optimum)

Outputs:
  outputs/logs/routing_results.csv
  outputs/figures/routing_pso_convergence.png
  outputs/figures/routing_route_<source>.png   (5 sources)

Run:  python -m experiments.run_routing
"""

import csv
import math
import os
import sys

from hasl.config import ensure_output_dirs, load_config
from hasl.swarm.routing import (BS, build_graph, dijkstra_route, exhaustive_route, pso_route,
                                transmitter_battery_avg)
from hasl.swarm.swarm import build_swarm
from hasl.viz.plots import plot_pso_convergence, plot_route

EPS = 1e-6

CSV_COLUMNS = [
    "source", "tier", "feasible",
    "route", "relays_MEASURED", "distance_m_MODELED", "transmitter_battery_avg_pct_MODELED",
    "fitness_pso_MODELED", "fitness_dijkstra_MODELED", "fitness_optimal_MODELED",
    "pso_vs_dijkstra", "pso_is_optimal",
    "iterations_to_converge_MEASURED", "iterations_run_MEASURED", "time_s_MEASURED",
    "dijkstra_route", "dijkstra_relays_MEASURED", "dijkstra_distance_m_MODELED", "dijkstra_time_s_MEASURED",
    "exhaustive_routes_enumerated_MEASURED", "exhaustive_time_s_MEASURED",
    "pso_optimal_rate_over_seeds_MEASURED", "pso_beats_or_equals_dijkstra_rate_over_seeds_MEASURED",
]


def compare(a, b):
    if a < b - EPS:
        return "better"
    if a <= b + EPS:
        return "equal"
    return "worse"


def main():
    cfg = load_config()
    ensure_output_dirs(cfg)
    rc = cfg["routing"]
    swarm = build_swarm(15, cfg)
    pos = {n: d.pos for n, d in swarm.items()}
    bat = {n: d.start_battery_pct for n, d in swarm.items()}
    tiers = {n: d.tier for n, d in swarm.items()}
    bs = tuple(cfg["swarm"]["base_station_pos"])
    R = cfg["radio"]["comm_range_m"]
    nodes, coords, adj = build_graph(pos, bs, R)

    print("=" * 78)
    print(f" PHASE 2: PSO ROUTING | 15 drones | comm range {R:.0f} m | fitness '{rc['fitness']}'"
          f" (F = D - {rc['battery_weight']} * B)")
    p = rc["pso"]
    print(f" PSO: {p['particles']} particles, <= {p['iterations']} iterations (patience {p['patience']}), "
          f"w={p['w']}, c1={p['c1']}, c2={p['c2']}, v_max={p['v_max']}, seed={p['seed']}")
    print("=" * 78)

    rows, results = [], {}
    for src in pos:
        pso = pso_route(src, pos, bat, bs, cfg)
        dij = dijkstra_route(src, pos, bat, bs, cfg)
        opt = exhaustive_route(src, pos, bat, bs, cfg)
        results[src] = (pso, dij, opt)
        seeds = rc["robustness_seeds"]
        reruns = [pso_route(src, pos, bat, bs, cfg, seed=s) for s in range(seeds)] if pso.feasible else []
        opt_rate = sum(abs(r.fitness - opt.fitness) <= EPS for r in reruns) / seeds if reruns else float("nan")
        dij_rate = sum(r.fitness <= dij.fitness + EPS for r in reruns) / seeds if reruns else float("nan")
        B = transmitter_battery_avg(pso.route, bat) if pso.feasible else float("nan")
        row = {
            "source": src, "tier": tiers[src], "feasible": pso.feasible,
            "route": "->".join(pso.route), "relays_MEASURED": pso.relays,
            "distance_m_MODELED": f"{pso.distance_m:.2f}", "transmitter_battery_avg_pct_MODELED": f"{B:.2f}",
            "fitness_pso_MODELED": f"{pso.fitness:.4f}", "fitness_dijkstra_MODELED": f"{dij.fitness:.4f}",
            "fitness_optimal_MODELED": f"{opt.fitness:.4f}",
            "pso_vs_dijkstra": compare(pso.fitness, dij.fitness) if pso.feasible else "infeasible",
            "pso_is_optimal": pso.feasible and abs(pso.fitness - opt.fitness) <= EPS,
            "iterations_to_converge_MEASURED": pso.iterations_to_converge,
            "iterations_run_MEASURED": pso.iterations_run, "time_s_MEASURED": f"{pso.time_s:.4f}",
            "dijkstra_route": "->".join(dij.route), "dijkstra_relays_MEASURED": dij.relays,
            "dijkstra_distance_m_MODELED": f"{dij.distance_m:.2f}", "dijkstra_time_s_MEASURED": f"{dij.time_s:.6f}",
            "exhaustive_routes_enumerated_MEASURED": opt.iterations_run,
            "exhaustive_time_s_MEASURED": f"{opt.time_s:.4f}",
            "pso_optimal_rate_over_seeds_MEASURED": f"{opt_rate:.2f}",
            "pso_beats_or_equals_dijkstra_rate_over_seeds_MEASURED": f"{dij_rate:.2f}",
        }
        rows.append(row)
        print(f"{src:9s} {tiers[src]:6s} PSO {row['route']:52s} F={pso.fitness:8.2f} | "
              f"Dijkstra F={dij.fitness:8.2f} ({row['pso_vs_dijkstra']}) | optimum F={opt.fitness:8.2f} | "
              f"conv@{pso.iterations_to_converge:3d} | {pso.time_s:.3f}s")

    csv_path = os.path.join(cfg["paths"]["logs"], "routing_results.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        w.writerows(rows)

    feas = [r for r in rows if r["feasible"]]
    n_eq_or_better = sum(r["pso_vs_dijkstra"] in ("better", "equal") for r in feas)
    n_better = sum(r["pso_vs_dijkstra"] == "better" for r in feas)
    n_opt = sum(bool(r["pso_is_optimal"]) for r in feas)
    print("-" * 78)
    print(f"PSO equals or beats Dijkstra on F: {n_eq_or_better}/{len(feas)} sources "
          f"(strictly better: {n_better}, equal: {n_eq_or_better - n_better})")
    print(f"PSO reaches the exhaustive optimum: {n_opt}/{len(feas)} sources (seed {p['seed']})")
    rates = [float(r["pso_optimal_rate_over_seeds_MEASURED"]) for r in feas]
    print(f"Over {rc['robustness_seeds']} seeds per source: mean optimum-hit rate {sum(rates) / len(rates):.2f}, "
          f"min {min(rates):.2f}")

    # ---- figures
    examples = rc["example_sources"] or sorted(pos, key=lambda n: -math.dist(pos[n], bs))[:5]
    figs, panels = [], []
    for src in examples:
        pso, dij, opt = results[src]
        title = (f"{src} ({tiers[src]}): {' -> '.join(pso.route)}\n"
                 f"relays {pso.relays} | D = {pso.distance_m:.1f} m | F = {pso.fitness:.2f} "
                 f"(Dijkstra F = {dij.fitness:.2f}, optimum F = {opt.fitness:.2f})")
        figs.append(plot_route(coords, adj, pso.route, tiers, bat, R, title,
                               os.path.join(cfg["paths"]["figures"], f"routing_route_{src}.png")))
        panels.append({"source": src, "history": pso.history, "mean_history": pso.mean_history,
                       "converged_at": pso.iterations_to_converge, "dijkstra_f": dij.fitness})
    figs.insert(0, plot_pso_convergence(
        panels, os.path.join(cfg["paths"]["figures"], "routing_pso_convergence.png"),
        ylabel=f"F = D - {rc['battery_weight']} B   (lower is better)"))

    print("\nSaved:")
    for pth in [csv_path] + figs:
        print("  ", pth)
    return 0 if len(feas) == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
