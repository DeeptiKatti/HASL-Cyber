"""
experiments/phase4_figures.py   - build the Phase 4 figures from the CSV logs (latest run of each kind)

    python -m experiments.phase4_figures
"""

import csv
import os
import sys

from hasl.config import load_config
from hasl.viz.plots import plot_images_vs_time, plot_staleness, plot_tier_benchmark, plot_training_loss


def _read(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def latest_runs(logs):
    """{('sync', 0.0) | ('async', 0.0) | ('async', 1.0): run_id} - most recent completed run of each kind."""
    out = {}
    for r in _read(os.path.join(logs, "training_summary.csv")):
        if "pilot" in r["run_id"]:
            continue
        out[(r["mode"], float(r["gamma"]))] = r["run_id"]
    return out


def label(mode, gamma):
    return "sync" if mode == "sync" else f"async gamma={gamma:g}"


def make_all(cfg=None):
    cfg = cfg or load_config()
    logs, figs = cfg["paths"]["logs"], cfg["paths"]["figures"]
    runs = latest_runs(logs)
    order = [k for k in (("sync", 0.0), ("async", 0.0), ("async", 1.0)) if k in runs]
    train = _read(os.path.join(logs, "training_log.csv"))
    tl = _read(os.path.join(logs, "training_timeline.csv"))
    by_run = {rid: [r for r in train if r["run_id"] == rid] for rid in runs.values()}
    out = []
    if order:
        out.append(plot_training_loss([(label(*k), by_run[runs[k]]) for k in order],
                                      os.path.join(figs, "phase4_training_loss.png")))
        asyn = [k for k in order if k[0] == "async"]
        if asyn:
            out.append(plot_staleness([(label(*k), by_run[runs[k]]) for k in asyn],
                                      os.path.join(figs, "phase4_staleness.png")))
        curves = []
        for k in order:
            rows = [r for r in tl if r["run_id"] == runs[k]]
            pts = lambda c: [(int(r["images_seen"]), float(r["t_s"])) for r in rows if r["clock"] == c]  # noqa: E731
            curves.append((label(*k), pts("MEASURED"), pts("MODELED")))
        out.append(plot_images_vs_time(curves, os.path.join(figs, "phase4_images_vs_time.png")))
    bench = _read(os.path.join(logs, "tier_benchmark.csv"))
    if bench:
        out.append(plot_tier_benchmark(bench, os.path.join(figs, "phase4_tier_benchmark.png")))
    return out


if __name__ == "__main__":
    for p in make_all():
        print(p)
    sys.exit(0)
