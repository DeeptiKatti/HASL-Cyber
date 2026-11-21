"""
experiments/phase5_analysis.py   - Phase 5 summaries, report figures and outputs/RESULTS_FOR_REPORT.md

Reads only CSV logs (nothing is re-run):
  phase5_missions.csv, phase5_nodes.csv, routing_stress.csv  (Phase 5)
  compression_results.csv (Phase 1), routing_results.csv (Phase 2), mission_log.csv (Phase 3),
  training_summary.csv / eval_results.csv / straggler_summary.csv / training_log.csv (Phase 4)
Writes:
  outputs/logs/phase5_scaling_summary.csv, phase5_baselines_summary.csv, routing_stress_summary.csv
  outputs/figures/fig_*.png (300 dpi)
  outputs/RESULTS_FOR_REPORT.md

Statistics: every metric is first averaged over the messages / drones of ONE mission, then mean and
sample standard deviation (ddof = 1) are taken over the seeds (one mission per seed). KB = 1024 bytes.

    python -m experiments.phase5_analysis
"""

import csv
import os
import statistics
import sys

import numpy as np

from hasl.config import load_config
from hasl.viz import plots as PL

plt = PL.plt
KB = 1024.0


# ============================================================================ reading / statistics
def read(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def mean_std(values):
    v = [float(x) for x in values]
    if not v:
        return float("nan"), float("nan")
    return statistics.mean(v), (statistics.stdev(v) if len(v) > 1 else 0.0)


def _f(r, k):
    return float(r[k])


def run_metrics(mrows, nrows):
    """Per-mission metrics: means over the delivered messages (mrows) and over all drones (nrows)."""
    ok = [r for r in mrows if not r["error"]]
    m = {"messages": len(mrows), "delivered": len(ok), "failed": len(mrows) - len(ok)}
    if ok:
        mean = lambda k: statistics.mean(_f(r, k) for r in ok)  # noqa: E731
        m.update({
            "payload_KB": mean("payload_bytes_MEASURED") / KB,
            "n_packets": mean("n_packets"),
            "packets_sent": mean("packets_sent_source_MEASURED"),
            "packets_received": mean("packets_received_bs_MEASURED"),
            "pdr": mean("packet_delivery_ratio_MEASURED"),
            "retransmissions": mean("retransmissions_MEASURED"),
            "relays_per_route": mean("num_relays_MEASURED"),
            "relays_min": min(int(r["num_relays_MEASURED"]) for r in ok),
            "relays_max": max(int(r["num_relays_MEASURED"]) for r in ok),
            "delay_measured_s": mean("e2e_wallclock_s_MEASURED"),
            "delay_modeled_s": mean("e2e_delay_s_MODELED"),
            "cpu_wait_s": mean("cpu_wait_s_MEASURED"),
            "client_compute_s": mean("client_compute_s_MEASURED"),
            "server_compute_s": mean("server_compute_s_MEASURED"),
            "air_delay_s": mean("air_delay_s_MODELED"),
            # total bytes / total loopback time: robust to the ~1 ms steps of time.time() on this laptop
            "throughput_measured_KBps": sum(_f(r, "payload_bytes_MEASURED") for r in ok)
                                        / max(sum(_f(r, "loopback_transfer_s_MEASURED") for r in ok), 1e-9) / KB,
            "throughput_modeled_KBps": mean("throughput_air_bps_MODELED") / 8 / KB,
            "incomplete_tensors": sum(r["tensor_sha256_ok_MEASURED"] != "True" for r in ok),
            "top1_agreement": statistics.mean(r["top1_matches_full_MEASURED"] == "True" for r in ok),
            "max_logit_diff": max(_f(r, "logits_max_abs_diff_vs_full_MEASURED") for r in ok),
        })
    if nrows:
        rel = [r for r in nrows if r["role"] == "source+relay"]
        src = [r for r in nrows if r["role"] == "source only"]
        e = lambda rows: statistics.mean(_f(r, "energy_total_J_MODELED") for r in rows) if rows else float("nan")  # noqa: E731
        d = lambda rows: statistics.mean(_f(r, "battery_drop_pct_MODELED") for r in rows) if rows else float("nan")  # noqa: E731
        m.update({
            "energy_per_drone_J": e(nrows), "energy_source_only_J": e(src), "energy_relay_J": e(rel),
            "battery_drop_pct": d(nrows), "battery_drop_source_only_pct": d(src), "battery_drop_relay_pct": d(rel),
            "min_battery_end_pct": min(_f(r, "battery_end_pct_MODELED") for r in nrows),
            "data_tx_per_drone_KB": statistics.mean(_f(r, "bytes_tx_MEASURED") for r in nrows) / KB,
            "max_energy_drone_J": max(_f(r, "energy_total_J_MODELED") for r in nrows),       # hotspot drone
            "max_battery_drop_pct": max(_f(r, "battery_drop_pct_MODELED") for r in nrows),
            "n_relay_drones": len(rel),
        })
    return m


METRIC_LABELS = {   # metric -> (unit, MEASURED / MODELED)
    "payload_KB": ("KB per message", "MEASURED"), "n_packets": ("packets per message", "MEASURED"),
    "packets_sent": ("packets per message (source)", "MEASURED"),
    "packets_received": ("packets per message (Base Station)", "MEASURED"), "pdr": ("ratio", "MEASURED"),
    "retransmissions": ("packets per message", "MEASURED (emulated TCP recovery of modeled loss)"),
    "relays_per_route": ("relays", "MEASURED"), "delay_measured_s": ("s", "MEASURED"),
    "delay_modeled_s": ("s", "MODELED"), "cpu_wait_s": ("s", "MEASURED"),
    "throughput_measured_KBps": ("KB/s (loopback)", "MEASURED"), "throughput_modeled_KBps": ("KB/s (air)", "MODELED"),
    "incomplete_tensors": ("messages per mission", "MEASURED"), "top1_agreement": ("fraction", "MEASURED"),
    "energy_per_drone_J": ("J", "MODELED"), "energy_source_only_J": ("J", "MODELED"), "energy_relay_J": ("J", "MODELED"),
    "battery_drop_pct": ("% points", "MODELED"), "battery_drop_source_only_pct": ("% points", "MODELED"),
    "battery_drop_relay_pct": ("% points", "MODELED"), "min_battery_end_pct": ("%", "MODELED"),
    "data_tx_per_drone_KB": ("KB per drone (incl. relaying, ACK, control)", "MEASURED"),
    "max_energy_drone_J": ("J, most-loaded drone of the mission", "MODELED"),
    "max_battery_drop_pct": ("% points, most-loaded drone of the mission", "MODELED"),
}


def group_runs(mrows, nrows, key):
    """{group key: {run_id: (mission rows, node rows)}}"""
    out = {}
    for r in mrows:
        out.setdefault(key(r), {}).setdefault(r["run_id"], ([], []))[0].append(r)
    for r in nrows:
        k = key(r)
        if k in out and r["run_id"] in out[k]:
            out[k][r["run_id"]][1].append(r)
    return out


def summarise(groups):
    """{key: {run: (m, n)}} -> {key: {"n_runs", "seeds", metric_mean, metric_std, ...}}"""
    out = {}
    for k, runs in groups.items():
        per = [run_metrics(m, n) for m, n in runs.values()]
        s = {"n_runs": len(per), "seeds": ";".join(sorted({m[0]["seed"] for m, _ in runs.values()})),
             "failed_messages": sum(p["failed"] for p in per),
             "n_redraws": ";".join(sorted({m[0]["n_redraws"] for m, _ in runs.values()}))}
        for metric in list(METRIC_LABELS) + ["relays_min", "relays_max", "max_logit_diff", "client_compute_s",
                                             "server_compute_s", "air_delay_s", "n_relay_drones"]:
            vals = [p[metric] for p in per if metric in p and not (isinstance(p[metric], float) and np.isnan(p[metric]))]
            if metric == "relays_min":
                s[metric] = min(vals) if vals else ""
            elif metric in ("relays_max", "max_logit_diff"):
                s[metric] = max(vals) if vals else ""
            else:
                s[f"{metric}_mean"], s[f"{metric}_std"] = mean_std(vals)
        out[k] = s
    return out


def write_summary(path, rows, lead):
    cols = lead + [c for c in rows[0] if c not in lead]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


# ============================================================================ figures (300 dpi)
TR_COLOR = {"tcp": PL._SERIES[0], "udp": PL._SERIES[1]}


def _errline(ax, xs, s, metric, color, label, scale=1.0, ls="-"):
    y = [s[n][f"{metric}_mean"] * scale for n in xs]
    e = [s[n][f"{metric}_std"] * scale for n in xs]
    ax.errorbar(xs, y, yerr=e, color=color, lw=2, ls=ls, marker="o", ms=5, mec="white", mew=1, capsize=3,
                label=label)


def _axes(ax, ylabel, title=None, xs=None):
    ax.set_xlabel("number of drones N", fontsize=8.5, color=PL._INK_MUTED)
    ax.set_ylabel(ylabel, fontsize=8.5, color=PL._INK_MUTED)
    if xs:
        ax.set_xticks(xs)
    if title:
        ax.set_title(title, fontsize=9.5, color=PL._INK, loc="left")
    PL._style(ax)


def fig_vs_nodes(scal, sizes, panels, path, suptitle, note):
    """panels: list of (title, ylabel, [(metric, transport, label, color, ls, scale)])."""
    fig, axes = plt.subplots(1, len(panels), figsize=(max(5.4 * len(panels), 9.5), 3.9), squeeze=False)
    for ax, (title, ylabel, series) in zip(axes[0], panels):
        for metric, tr, label, color, ls, scale in series:
            s = {n: scal[(n, tr)] for n in sizes if (n, tr) in scal}
            xs = sorted(s)
            if xs:
                _errline(ax, xs, s, metric, color, label, scale, ls)
        _axes(ax, ylabel, title, sizes)
        ax.legend(fontsize=7.5, frameon=False)
    fig.suptitle(suptitle, fontsize=10.5, color=PL._INK)
    fig.text(0.01, 0.0, note, fontsize=7, color=PL._INK_MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return PL._save(fig, path, dpi=300)


def fig_battery(nrows, path, run_id):
    rows = sorted([r for r in nrows if r["run_id"] == run_id], key=lambda r: int(r["drone"].split("_")[1]))
    names = [r["drone"].replace("Drone_", "D") for r in rows]
    start = [_f(r, "battery_start_pct_MODELED") for r in rows]
    end = [_f(r, "battery_end_pct_MODELED") for r in rows]
    drop = [_f(r, "battery_drop_pct_MODELED") for r in rows]
    relay = [r["role"] == "source+relay" for r in rows]
    xs = np.arange(len(rows))
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6.2), sharex=True, gridspec_kw={"height_ratios": [1.2, 1]})
    a1.bar(xs - 0.2, start, 0.38, color=PL._SERIES[0], edgecolor="white", lw=1.5, label="start of mission")
    a1.bar(xs + 0.2, end, 0.38, color=PL._SERIES[2], edgecolor="white", lw=1.5, label="end of mission")
    a1.set_ylim(0, 110)
    _axes(a1, "battery (%)  [MODELED]", "Battery at start and end of one mission (N = 15, TCP, seed 42)")
    a1.set_xlabel("")
    a1.legend(fontsize=7.5, frameon=False, ncol=2, loc="upper left")
    cols = [PL._SERIES[1] if r else PL._SERIES[0] for r in relay]
    a2.bar(xs, drop, 0.6, color=cols, edgecolor="white", lw=1.5)
    for x, d in zip(xs, drop):
        a2.text(x, d, f"{d:.3f}", ha="center", va="bottom", fontsize=6.5, color=PL._INK)
    a2.bar([0], [0], color=PL._SERIES[0], label="source only")
    a2.bar([0], [0], color=PL._SERIES[1], label="source + relay")
    a2.set_ylim(0, max(drop) * 1.25)
    _axes(a2, "battery drop (% points)  [MODELED]", "Drop per drone (every drone sends one image)")
    a2.set_xlabel("drone", fontsize=8.5, color=PL._INK_MUTED)
    a2.set_xticks(xs)
    a2.set_xticklabels([f"{n}\n{r['tier'][0]}" for n, r in zip(names, rows)], fontsize=7)
    a2.legend(fontsize=7.5, frameon=False, loc="upper left")
    fig.tight_layout()
    return PL._save(fig, path, dpi=300)


BASE_ORDER = ["pso_float32", "direct", "float16", "int8", "raw224", "jpeg224"]
BASE_LABEL = {"pso_float32": "HEAR-ViT\nPSO, f32", "direct": "direct\n1 hop", "float16": "smashed\nfloat16",
              "int8": "smashed\nint8", "raw224": "raw\nimage", "jpeg224": "JPEG\nimage"}


def fig_baselines(base, path):
    order = [v for v in BASE_ORDER if v in base]
    panels = [("payload_KB", "data per message (KB)  [MEASURED]"),
              ("data_tx_per_drone_KB", "data sent per drone (KB)  [MEASURED]"),
              ("delay_modeled_s", "e2e delay (s)  [MODELED, 6 Mbit/s]"),
              ("delay_measured_s", "e2e delay (s)  [MEASURED, loopback]"),
              ("energy_per_drone_J", "energy per drone (J)  [MODELED]"),
              ("max_battery_drop_pct", "max battery drop, one drone (% pts)  [MODELED]")]
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.2))
    xs = np.arange(len(order))
    for ax, (metric, ylabel) in zip(axes.flat, panels):
        y = [base[v][f"{metric}_mean"] for v in order]
        e = [base[v][f"{metric}_std"] for v in order]
        cols = [PL._ACCENT if v == "pso_float32" else PL._GRID for v in order]
        ax.bar(xs, y, 0.65, yerr=e, capsize=3, color=cols, edgecolor="white", lw=1.5,
               error_kw={"ecolor": PL._INK_MUTED, "lw": 1})
        for x, v, err in zip(xs, y, e):
            ax.text(x, v + err + max(y) * 0.02, f"{v:,.0f}" if v >= 100 else f"{v:.3g}", ha="center", va="bottom",
                    fontsize=7, color=PL._INK)
        ax.set_ylim(0, max(v + err for v, err in zip(y, e)) * 1.2)
        ax.set_xticks(xs)
        ax.set_xticklabels([BASE_LABEL[v] for v in order], fontsize=7.5)
        ax.set_ylabel(ylabel, fontsize=8, color=PL._INK_MUTED)
        PL._style(ax)
    fig.suptitle("Baselines at N = 15 drones, TCP (mean ± std over seeds; HEAR-ViT highlighted)", fontsize=10.5,
                 color=PL._INK)
    fig.text(0.01, 0.0, "direct: one hop, comm range ignored; loss capped at 10 % beyond 200 m (FAVOURS direct), "
                        "energy with full d². JPEG / raw: full ViT runs at the Base Station (no ViT on the drone). "
                        "Min remaining battery is not shown: it is set by the start batteries (65-66 %).",
             fontsize=7, color=PL._INK_MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    return PL._save(fig, path, dpi=300)


def fig_stress(rows, path):
    sizes = sorted({int(r["n_drones"]) for r in rows})
    xs = np.arange(len(sizes))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    ms = [mean_std([r["pso_minus_dijkstra_F"] for r in rows if int(r["n_drones"]) == n]) for n in sizes]
    a1.bar(xs, [m[0] for m in ms], 0.5, yerr=[m[1] for m in ms], capsize=3, color=PL._SERIES[0], edgecolor="white",
           lw=1.5, error_kw={"ecolor": PL._INK_MUTED})
    a1.axhline(0, color=PL._INK, lw=1)
    for x, n, m in zip(xs, sizes, ms):
        sel = [r["pso_vs_dijkstra"] for r in rows if int(r["n_drones"]) == n]
        a1.text(x + 0.3, m[0], f"mean {m[0]:+.1f}\nPSO better {sel.count('better')}\nequal {sel.count('equal')}\n"
                f"worse {sel.count('worse')}\nof {len(sel)} routes", fontsize=7, color=PL._INK, va="center")
    a1.set_xlim(-0.6, len(sizes) - 0.1)
    w = 0.36
    for j, (k, lab, col) in enumerate((("pso_time_s_MEASURED", "PSO", PL._SERIES[0]),
                                       ("dijkstra_time_s_MEASURED", "Dijkstra", PL._SERIES[1]))):
        tm = [mean_std([r[k] for r in rows if int(r["n_drones"]) == n]) for n in sizes]
        pos = xs + (j - 0.5) * w
        a2.bar(pos, [m[0] for m in tm], w * 0.95, yerr=[m[1] for m in tm], capsize=3,
               color=col, edgecolor="white", lw=1.5, label=lab, error_kw={"ecolor": PL._INK_MUTED})
        for x, m in zip(pos, tm):
            a2.text(x, (m[0] + m[1]) * 1.25, f"{m[0] * 1000:.2g} ms", ha="center", fontsize=7, color=PL._INK)
    a2.set_yscale("log")
    a2.set_ylim(top=0.5)
    for ax, yl, t in ((a1, "F(PSO) − F(Dijkstra) per route  [MODELED]\n(< 0: PSO better, > 0: PSO worse)",
                       "Route quality: PSO minus Dijkstra"),
                      (a2, "search time per route (s, log scale)  [MEASURED]", "Runtime")):
        ax.set_xticks(xs)
        ax.set_xticklabels([f"N = {n}" for n in sizes], fontsize=8.5)
        ax.set_ylabel(yl, fontsize=8, color=PL._INK_MUTED)
        ax.set_title(t, fontsize=9.5, color=PL._INK, loc="left")
        PL._style(ax)
    a2.legend(fontsize=7.5, frameon=False, loc="upper left")
    fig.suptitle("Routing stress test: PSO vs Dijkstra (10 farthest sources x 5 seeds per N, mean ± std)",
                 fontsize=10.5, color=PL._INK)
    fig.tight_layout()
    return PL._save(fig, path, dpi=300)


# ============================================================================ main analysis
def analyse_all(cfg=None):
    cfg = cfg or load_config()
    logs, figs = cfg["paths"]["logs"], cfg["paths"]["figures"]
    mrows = read(os.path.join(logs, "phase5_missions.csv"))
    nrows = read(os.path.join(logs, "phase5_nodes.csv"))
    stress = read(os.path.join(logs, "routing_stress.csv"))
    sizes = cfg["swarm"]["scaling_sizes"]

    scal_m = [r for r in mrows if r["experiment"] == "scaling"]
    scal_n = [r for r in nrows if r["experiment"] == "scaling"]
    scal = summarise(group_runs(scal_m, scal_n, lambda r: (int(r["n_drones"]), r["transport"])))
    base_m = [r for r in mrows if r["experiment"] == "baseline" or
              (r["experiment"] == "scaling" and r["n_drones"] == "15" and r["transport"] == "tcp")]
    base_n = [r for r in nrows if r["experiment"] == "baseline" or
              (r["experiment"] == "scaling" and r["n_drones"] == "15" and r["transport"] == "tcp")]
    base = summarise(group_runs(base_m, base_n, lambda r: r["variant"]))

    srows = [{"n_drones": n, "transport": t, **scal[(n, t)]} for n, t in sorted(scal)]
    write_summary(os.path.join(logs, "phase5_scaling_summary.csv"), srows, ["n_drones", "transport"])
    brows = [{"variant": v, **base[v]} for v in BASE_ORDER if v in base]
    write_summary(os.path.join(logs, "phase5_baselines_summary.csv"), brows, ["variant"])
    st = []
    for n in sorted({int(r["n_drones"]) for r in stress}):
        sel = [r for r in stress if int(r["n_drones"]) == n]
        d = {"n_drones": n, "routes": len(sel), "seeds": ";".join(sorted({r["seed"] for r in sel})),
             "n_redraws": ";".join(sorted({r["n_redraws"] for r in sel})),
             "pso_better": sum(r["pso_vs_dijkstra"] == "better" for r in sel),
             "pso_equal": sum(r["pso_vs_dijkstra"] == "equal" for r in sel),
             "pso_worse": sum(r["pso_vs_dijkstra"] == "worse" for r in sel)}
        for k in ("fitness_pso_MODELED", "fitness_dijkstra_MODELED", "pso_minus_dijkstra_F", "pso_time_s_MEASURED",
                  "dijkstra_time_s_MEASURED", "pso_relays_MEASURED", "dijkstra_relays_MEASURED",
                  "pso_distance_m_MODELED", "dijkstra_distance_m_MODELED"):
            d[f"{k}_mean"], d[f"{k}_std"] = mean_std([r[k] for r in sel])
        st.append(d)
    if st:
        write_summary(os.path.join(logs, "routing_stress_summary.csv"), st, ["n_drones"])

    # ---- figures
    out = []
    note = ("Mean ± std over seeds (one mission per seed, every drone sends one image). "
            "MEASURED = this laptop over loopback; MODELED = radio model (6 Mbit/s, first-order energy).")
    T, U = TR_COLOR["tcp"], TR_COLOR["udp"]
    out.append(fig_vs_nodes(scal, sizes, [("Packet delivery ratio at the Base Station", "PDR  [MEASURED]",
                                           [("pdr", "tcp", "TCP (emulated recovery)", T, "-", 1),
                                            ("pdr", "udp", "UDP (no recovery)", U, "-", 1)])],
                            os.path.join(figs, "fig_4_2_7_pdr_tcp_vs_udp.png"), "PDR vs swarm size: TCP vs UDP", note))
    run15 = sorted({r["run_id"] for r in scal_n if r["n_drones"] == "15" and r["transport"] == "tcp" and r["seed"] == "42"})
    if run15:
        out.append(fig_battery(nrows, os.path.join(figs, "fig_4_2_8_battery_start_end.png"), run15[-1]))
    out.append(fig_vs_nodes(scal, sizes, [
        ("MEASURED (loopback, includes Base Station queueing)", "end-to-end delay per image (s)",
         [("delay_measured_s", "tcp", "TCP", T, "-", 1), ("delay_measured_s", "udp", "UDP", U, "-", 1)]),
        ("MODELED (compute + air at 6 Mbit/s + server)", "end-to-end delay per image (s)",
         [("delay_modeled_s", "tcp", "TCP", T, "-", 1), ("delay_modeled_s", "udp", "UDP", U, "-", 1)])],
        os.path.join(figs, "fig_4_2_9_delay_vs_nodes.png"), "End-to-end delay vs swarm size", note))
    out.append(fig_vs_nodes(scal, sizes, [
        ("MEASURED (loopback transfer)", "throughput per message (KB/s)",
         [("throughput_measured_KBps", "tcp", "TCP", T, "-", 1), ("throughput_measured_KBps", "udp", "UDP", U, "-", 1)]),
        ("MODELED (air, 6 Mbit/s link)", "throughput per message (KB/s)",
         [("throughput_modeled_KBps", "tcp", "TCP", T, "-", 1), ("throughput_modeled_KBps", "udp", "UDP", U, "-", 1)])],
        os.path.join(figs, "fig_4_2_10_throughput_vs_nodes.png"), "Throughput vs swarm size", note))
    out.append(fig_vs_nodes(scal, sizes, [
        (f"{tr.upper()}", "energy per drone per mission (J)  [MODELED]",
         [("energy_per_drone_J", tr, "all drones", PL._SERIES[2], "-", 1),
          ("energy_source_only_J", tr, "source only", PL._SERIES[0], "--", 1),
          ("energy_relay_J", tr, "source + relay", PL._SERIES[1], "--", 1)]) for tr in ("tcp", "udp")],
        os.path.join(figs, "fig_4_2_11_energy_vs_nodes.png"), "Energy per drone vs swarm size", note))
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.4))
    for ax, (metric, yl, t) in zip(axes.flat, (("pdr", "PDR  [MEASURED]", "Packet delivery ratio"),
                                               ("delay_modeled_s", "s  [MODELED]", "End-to-end delay per image"),
                                               ("energy_per_drone_J", "J  [MODELED]", "Energy per drone"),
                                               ("relays_per_route_mean", "relays  [MEASURED]", "Relays per route"))):
        metric = metric.replace("_mean", "")
        trs = ("tcp",) if metric == "relays_per_route" else ("tcp", "udp")   # same placements and routes
        for tr in trs:
            s = {n: scal[(n, tr)] for n in sizes if (n, tr) in scal}
            if s:
                _errline(ax, sorted(s), s, metric, TR_COLOR[tr],
                         "TCP = UDP (same placements, same routes)" if len(trs) == 1 else tr.upper())
        _axes(ax, yl, t, sizes)
        ax.legend(fontsize=7.5, frameon=False)
    fig.suptitle("HEAR-ViT summary vs swarm size (mean ± std over seeds)", fontsize=10.5, color=PL._INK)
    fig.tight_layout()
    out.append(PL._save(fig, os.path.join(figs, "fig_5_1_summary.png"), dpi=300))
    if base:
        out.append(fig_baselines(base, os.path.join(figs, "fig_baselines.png")))
    if stress:
        out.append(fig_stress(stress, os.path.join(figs, "fig_routing_stress.png")))

    from experiments.phase5_report import write_results_md
    md = write_results_md(cfg, scal, base, st)
    out.append(md)
    for p in out:
        print("wrote", p)
    return scal, base, st


if __name__ == "__main__":
    analyse_all()
    sys.exit(0)
