"""
experiments/run_tier_benchmark.py   (Phase 4: clean, isolated per-tier compute benchmark)

One tier at a time in this single process, with NO Base Station, relays or other drones running.
For each tier (Weak 2 / Medium 4 / Strong 6 ViT blocks on the drone):
  * thread setting:  limited   = the tier's torch_threads (1 / 2 / 4, emulated hardware)
                     unlimited = all threads PyTorch uses by default on this laptop
  * workload:        infer_b1  = drone inference half (ClientViT(cut)), batch 1, no gradients   (Phase 3)
                     train_b8  = drone training step: frozen prefix + its trainable block forward,
                                 backward of a gradient tensor, AdamW step, batch 8              (Phase 4)
  * `warmup` untimed runs, then `repeats` timed runs (time.perf_counter); median, Q1, Q3, IQR, min, max.

Output: outputs/logs/tier_benchmark.csv, outputs/figures/phase4_tier_benchmark.png

    python -m experiments.run_tier_benchmark
"""

import csv
import os
import sys
import time

import torch

from hasl.config import ensure_output_dirs, load_config
from hasl.models.split_vit import ClientViT
from hasl.training.core import stats
from hasl.training.model_parts import base_model, setup_drone

COLUMNS = ["tier", "vit_blocks", "threads", "thread_limited", "workload", "batch", "repeats",
           "median_s_MEASURED", "q1_s_MEASURED", "q3_s_MEASURED", "iqr_s_MEASURED", "min_s_MEASURED", "max_s_MEASURED"]


def time_it(fn, warmup, repeats):
    for _ in range(warmup):
        fn()
    out = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        out.append(time.perf_counter() - t0)
    return out


def main():
    cfg = load_config()
    ensure_output_dirs(cfg)
    b = cfg["benchmark"]
    default_threads = torch.get_num_threads()
    torch.manual_seed(0)
    model = base_model(cfg)
    x1 = torch.randn(1, 3, 224, 224)
    xb = torch.randn(b["train_batch"], 3, 224, 224)
    g = torch.randn(b["train_batch"], 197, 768)
    rows = []
    print(f"Isolated tier benchmark: {b['warmup']} warm-up + {b['repeats']} timed repeats, "
          f"default threads on this laptop = {default_threads}")
    for tier in ("Weak", "Medium", "Strong"):
        cut = cfg["tiers"][tier]["vit_blocks"]
        client = ClientViT(cut, model=model).eval()
        dm, opt = setup_drone(model, cut, cfg, drop_unused=False)

        def infer():
            with torch.no_grad():
                client(x1)

        def train():
            z = dm(xb)
            z.backward(g)
            opt.step()
            opt.zero_grad(set_to_none=True)

        for limited in (True, False):
            threads = cfg["tiers"][tier]["torch_threads"] if limited else default_threads
            torch.set_num_threads(threads)
            for workload, fn, batch in (("infer_b1", infer, 1), ("train_b8", train, b["train_batch"])):
                s = stats(time_it(fn, b["warmup"], b["repeats"]))
                rows.append({"tier": tier, "vit_blocks": cut, "threads": threads, "thread_limited": limited,
                             "workload": workload, "batch": batch, "repeats": b["repeats"],
                             **{f"{k}_s_MEASURED": f"{v:.5f}" for k, v in s.items()}})
                print(f"  {tier:6s} {cut} blocks | {threads} thr {'(limited)  ' if limited else '(unlimited)'} | "
                      f"{workload}: median {s['median'] * 1000:7.1f} ms  IQR {s['iqr'] * 1000:6.1f} ms  "
                      f"[{s['min'] * 1000:.1f} .. {s['max'] * 1000:.1f}]", flush=True)
        for p in dm.block.parameters():
            p.requires_grad = False
    torch.set_num_threads(default_threads)
    path = os.path.join(cfg["paths"]["logs"], "tier_benchmark.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    from hasl.viz.plots import plot_tier_benchmark
    fig = plot_tier_benchmark(rows, os.path.join(cfg["paths"]["figures"], "phase4_tier_benchmark.png"))
    print(f"Saved {path}\nSaved {fig}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
