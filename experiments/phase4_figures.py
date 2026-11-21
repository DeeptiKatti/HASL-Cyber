"""
experiments/phase4_figures.py   - build the Phase 4 figures from the CSV logs (latest run of each kind)

    python -m experiments.phase4_figures
"""

import csv
import os
import sys

from hasl.config import load_config
from hasl.viz.plots import (plot_eval_comparison, plot_images_vs_time, plot_staleness, plot_tier_benchmark,
                            plot_training_loss)


def _read(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


TAGS = ["sync", "sync240", "async_g0", "async_g1"]
LABELS = {"sync": "sync (80 steps)", "sync240": "sync (240 steps)", "async_g0": "async gamma=0",
          "async_g1": "async gamma=1"}


def tag_of(run_id):
    return run_id.split("_", 2)[2] if run_id.count("_") >= 2 else run_id


def latest_runs(logs):
    """{tag: run_id} - most recent completed run of each kind (sync, sync240, async_g0, async_g1)."""
    out = {}
    for r in _read(os.path.join(logs, "training_summary.csv")):
        if tag_of(r["run_id"]) in TAGS:
            out[tag_of(r["run_id"])] = r["run_id"]
    return out


def make_all(cfg=None):
    cfg = cfg or load_config()
    logs, figs = cfg["paths"]["logs"], cfg["paths"]["figures"]
    runs = latest_runs(logs)
    order = [k for k in TAGS if k in runs]
    train = _read(os.path.join(logs, "training_log.csv"))
    tl = _read(os.path.join(logs, "training_timeline.csv"))
    by_run = {rid: [r for r in train if r["run_id"] == rid] for rid in runs.values()}
    out = []
    if order:
        out.append(plot_training_loss([(LABELS[k], by_run[runs[k]]) for k in order],
                                      os.path.join(figs, "phase4_training_loss.png")))
        asyn = [k for k in order if k.startswith("async")]
        if asyn:
            out.append(plot_staleness([(LABELS[k], by_run[runs[k]]) for k in asyn],
                                      os.path.join(figs, "phase4_staleness.png")))
        curves = []
        for k in order:
            rows = [r for r in tl if r["run_id"] == runs[k]]
            pts = lambda c: [(int(r["images_seen"]), float(r["t_s"])) for r in rows if r["clock"] == c]  # noqa: E731
            curves.append((LABELS[k], pts("MEASURED"), pts("MODELED")))
        out.append(plot_images_vs_time(curves, os.path.join(figs, "phase4_images_vs_time.png")))
        ev = [r for r in _read(os.path.join(logs, "eval_results.csv")) if r["subset"] == "all"]
        groups = [(LABELS[k], {r["tier"]: float(r["mAP_MEASURED"]) for r in ev if r["run_id"] == runs[k]}) for k in order]
        refs = {}
        for rid, lab in (("reference_untrained", "untrained head"), ("reference_prevalence", "chance (class prevalence)")):
            vals = [float(r["mAP_MEASURED"]) for r in ev if r["run_id"] == rid]
            if vals:
                refs[lab] = vals[-1]
        if all(g[1] for g in groups):
            out.append(plot_eval_comparison(groups, refs, os.path.join(figs, "phase4_eval_comparison.png")))
    bench = _read(os.path.join(logs, "tier_benchmark.csv"))
    if bench:
        out.append(plot_tier_benchmark(bench, os.path.join(figs, "phase4_tier_benchmark.png")))
    out += make_straggler(cfg)
    return out


STRAGGLER_TAGS = ["async_g0_straggler", "async_g1_straggler"]
STRAGGLER_LABELS = {"async_g0_straggler": "async gamma=0, straggler", "async_g1_straggler": "async gamma=1, straggler"}
SYNC_REPLAY_LABEL = "sync 240 steps (time MODELED replay)"


def make_straggler(cfg):
    """Item 3 figures: the Weak drone sleeps its MODELED air delay (async runs MEASURED; sync = MODELED replay)."""
    logs, figs = cfg["paths"]["logs"], cfg["paths"]["figures"]
    runs = {}
    for r in _read(os.path.join(logs, "training_summary.csv")):
        if tag_of(r["run_id"]) in STRAGGLER_TAGS:
            runs[tag_of(r["run_id"])] = r["run_id"]
    order = [k for k in STRAGGLER_TAGS if k in runs]
    if not order:
        return []
    out = []
    train = _read(os.path.join(logs, "training_log.csv"))
    out.append(plot_staleness([(STRAGGLER_LABELS[k], [r for r in train if r["run_id"] == runs[k]]) for k in order],
                              os.path.join(figs, "phase4_straggler_staleness.png"),
                              suptitle="Staleness per tier when the Weak drone is a straggler "
                                       "(emulated air delay = sleep of MODELED value, Weak drone only)"))
    tl = _read(os.path.join(logs, "training_timeline.csv"))
    pts = lambda rid, c: [(int(r["images_seen"]), float(r["t_s"])) for r in tl if r["run_id"] == rid and r["clock"] == c]  # noqa: E731
    curves = [(STRAGGLER_LABELS[k], pts(runs[k], "MEASURED"), pts(runs[k], "MODELED")) for k in order]
    rep = sorted({r["run_id"] for r in tl if r["run_id"].endswith("_sync240_straggler_replay")})
    if rep:
        curves.append((SYNC_REPLAY_LABEL, pts(rep[-1], "MODELED_STRAGGLER_CLOCK"), pts(rep[-1], "MODELED")))
    out.append(plot_images_vs_time(
        curves, os.path.join(figs, "phase4_straggler_images_vs_time.png"),
        titles=("Straggler clock: async MEASURED; sync MODELED replay (dashed)",
                "MODELED timeline (measured compute + modeled 6 Mbit/s air delay)"),
        suptitle="Weak drone as straggler: images processed over time", dashed_left=(SYNC_REPLAY_LABEL,)))
    ev = [r for r in _read(os.path.join(logs, "eval_results.csv")) if r["subset"] == "all"]
    groups = []
    sync240 = latest_runs(logs).get("sync240")
    if sync240:
        groups.append(("sync 240 steps (accuracy unaffected by timing)",
                       {r["tier"]: float(r["mAP_MEASURED"]) for r in ev if r["run_id"] == sync240}))
    groups += [(STRAGGLER_LABELS[k], {r["tier"]: float(r["mAP_MEASURED"]) for r in ev if r["run_id"] == runs[k]})
               for k in order]
    refs = {}
    for rid, lab in (("reference_untrained", "untrained head"), ("reference_prevalence", "chance (class prevalence)")):
        vals = [float(r["mAP_MEASURED"]) for r in ev if r["run_id"] == rid]
        if vals:
            refs[lab] = vals[-1]
    if all(g[1] for g in groups):
        out.append(plot_eval_comparison(groups, refs, os.path.join(figs, "phase4_straggler_eval.png"),
                                        title="Validation mAP per tier with the Weak drone as straggler"))
    return out


if __name__ == "__main__":
    for p in make_all():
        print(p)
    sys.exit(0)
