"""
hasl/viz/plots.py

All plotting for the project. Figures are SAVED to files only.
(Moved from src/graphs.py.)

Fix: the old plot_pso_network() called plt.show(), which blocks the program
until the window is closed (and would hang the backend). We use the
non-interactive "Agg" backend and only savefig().
"""

import math
import os

import numpy as np

import matplotlib

matplotlib.use("Agg")  # no GUI windows, ever
import matplotlib.pyplot as plt  # noqa: E402


_INK = "#1F2328"        # primary text
_INK_MUTED = "#57606A"  # secondary text
_GRID = "#D0D7DE"       # recessive grid / links
_ACCENT = "#0969DA"     # the one highlighted series (chosen route, PSO curve)
_TIER_MARKER = {"Weak": "o", "Medium": "s", "Strong": "^"}


def _save(fig, output_path, dpi=150):
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return output_path


# =========================================================================== Phase 2: routing figures
def plot_route(coords, adj, route, tiers, batteries, comm_range, title, output_path):
    """
    coords: {node: (x, y)} incl. "Base_Station"; adj: {node: [neighbours]} (comm-range graph);
    route: the EXACT route returned by the router; tiers / batteries: {drone: ...}.
    Light grey = every link within comm range; blue = the chosen route.
    """
    from matplotlib.lines import Line2D

    BS = "Base_Station"
    fig, ax = plt.subplots(figsize=(7.2, 7.2))
    drawn = set()
    for a, nbrs in adj.items():
        for b in nbrs:
            e = tuple(sorted((a, b)))
            if e in drawn:
                continue
            drawn.add(e)
            ax.plot(*zip(coords[a], coords[b]), color=_GRID, linewidth=0.8, zorder=1)
    for a, b in zip(route[:-1], route[1:]):
        ax.annotate("", xy=coords[b], xytext=coords[a], zorder=3,
                    arrowprops=dict(arrowstyle="-|>", color=_ACCENT, lw=2.4, mutation_scale=16,
                                    shrinkA=7, shrinkB=9))
    on_route = set(route)
    for n, (x, y) in coords.items():
        if n == BS:
            continue
        role_src, role_relay = n == route[0], n in on_route and n not in (route[0], BS)
        face = _ACCENT if (role_src or role_relay) else "white"
        ax.scatter(x, y, s=110 if role_src else 70, marker=_TIER_MARKER[tiers[n]], facecolor=face,
                   edgecolor=_INK if not role_src else _ACCENT, linewidth=1.6 if role_src else 1.0, zorder=4)
        label = f"{n.replace('Drone_', 'D')} ({batteries[n]:.0f}%)"
        # put the label on the side (of 4 options) farthest from other nodes, to avoid overlaps
        offsets = [(7, 7, "left"), (-7, 7, "right"), (7, -14, "left"), (-7, -14, "right")]
        others = [c for m, c in coords.items() if m != n]
        def clearance(o):
            lx, ly = x + o[0] + (25 if o[2] == "left" else -25), y + o[1]
            return min(math.dist((lx, ly), c) for c in others)
        dx, dy, ha = max(offsets, key=clearance)
        ax.text(x + dx, y + dy, label, fontsize=7.5, zorder=5, ha=ha,
                color=_INK if n in on_route else _INK_MUTED, weight="bold" if n in on_route else "normal")
    bx, by = coords[BS]
    ax.scatter(bx, by, marker="*", s=420, facecolor=_INK, edgecolor="white", linewidth=1.2, zorder=6)
    ax.text(bx + 9, by - 16, "Base Station", fontsize=8.5, color=_INK, weight="bold")

    legend = [
        Line2D([], [], color=_GRID, lw=1.2, label=f"link within comm range ({comm_range:.0f} m)"),
        Line2D([], [], color=_ACCENT, lw=2.4, label="chosen route"),
        Line2D([], [], ls="", marker="o", mfc="white", mec=_INK, label="Weak tier"),
        Line2D([], [], ls="", marker="s", mfc="white", mec=_INK, label="Medium tier"),
        Line2D([], [], ls="", marker="^", mfc="white", mec=_INK, label="Strong tier"),
        Line2D([], [], ls="", marker="*", mfc=_INK, mec=_INK, ms=12, label="Base Station"),
    ]
    ax.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3, fontsize=8, frameon=False)
    ax.set_xlim(-20, 520)
    ax.set_ylim(-20, 520)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)  [MODELED positions]", color=_INK_MUTED, fontsize=9)
    ax.set_ylabel("y (m)", color=_INK_MUTED, fontsize=9)
    ax.tick_params(colors=_INK_MUTED, labelsize=8)
    for s in ax.spines.values():
        s.set_color(_GRID)
    ax.set_title(title, fontsize=9.5, color=_INK, loc="left")
    return _save(fig, output_path)


def plot_pso_convergence(panels, output_path, ylabel="fitness F (lower is better)"):
    """
    Small multiples, one panel per source drone (single series each, so no colour legend needed).
    panels: list of {source, history (gbest F per iteration), converged_at, dijkstra_f, optimal_f}
    """
    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(3.3 * n, 3.4), sharex=False)
    axes = np.atleast_1d(axes)
    for ax, p in zip(axes, panels):
        h = p["history"]
        if p.get("mean_history"):
            m = p["mean_history"]
            ax.plot(range(len(m)), m, color=_INK_MUTED, lw=1.2, alpha=0.8, label="swarm mean of personal bests")
        ax.plot(range(len(h)), h, color=_ACCENT, lw=2, label="PSO global best F")
        ax.axhline(p["dijkstra_f"], color=_INK_MUTED, lw=1.2, ls="--", label="Dijkstra route F")
        ax.scatter([p["converged_at"]], [h[p["converged_at"]]], s=40, color=_ACCENT, zorder=3,
                   edgecolor="white", linewidth=1.5)
        ax.annotate(f"converged at it. {p['converged_at']}", (p["converged_at"], h[p["converged_at"]]),
                    textcoords="offset points", xytext=(6, 10), fontsize=7.5, color=_INK)
        finite = [v for v in list(h) + list(p.get("mean_history") or [])
                  if v == v and v < 1e3 * max(1.0, abs(p["dijkstra_f"]))]
        lo = min(finite + [p["dijkstra_f"]])
        hi = max(finite + [p["dijkstra_f"]])
        pad = max(5.0, 0.08 * (hi - lo))
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_title(f"{p['source']}", fontsize=10, color=_INK)
        ax.set_xlabel("iteration", fontsize=8.5, color=_INK_MUTED)
        ax.tick_params(colors=_INK_MUTED, labelsize=8)
        ax.grid(True, color=_GRID, lw=0.6)
        for s in ax.spines.values():
            s.set_color(_GRID)
    axes[0].set_ylabel(ylabel, fontsize=8.5, color=_INK_MUTED)
    axes[0].legend(fontsize=7.5, frameon=False, loc="upper right")
    fig.suptitle("PSO convergence (MEASURED run of the algorithm; F computed from MODELED positions + battery)",
                 fontsize=10.5, color=_INK)
    fig.tight_layout()
    return _save(fig, output_path)


# =========================================================================== Phase 1: JPEG figures


def _annotate_grid(ax, values, fmt, cmap, norm):
    """Write each cell's value, choosing dark or light ink for contrast against the cell colour."""
    for (r, c), v in np.ndenumerate(values):
        rgba = cmap(norm(v))
        lum = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
        ax.text(c, r, fmt(v), ha="center", va="center", fontsize=7.5,
                color=_INK if lum > 0.5 else "white")
    ax.set_xticks(range(8))
    ax.set_yticks(range(8))
    ax.tick_params(labelsize=7, colors=_INK_MUTED, length=0)


def plot_jpeg_block_example(pixels, dct_coeffs, qtable, quantised, rle_symbols, zigzag_values,
                            title, output_path):
    """
    One 8x8 luminance block through the lossy stages (all values MEASURED from a real image):
      pixels (0..255) -> DCT coefficients -> quantisation table -> quantised coefficients,
    plus the zig-zag sequence and run-length symbols underneath.
    """
    from matplotlib.colors import Normalize, TwoSlopeNorm

    fig = plt.figure(figsize=(14, 5.6))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 0.38], hspace=0.12, wspace=0.28)
    axes = [fig.add_subplot(gs[0, i]) for i in range(4)]

    gray = plt.get_cmap("gray")
    n0 = Normalize(0, 255)
    axes[0].imshow(pixels, cmap=gray, norm=n0)
    _annotate_grid(axes[0], pixels, lambda v: f"{v:.0f}", gray, n0)
    axes[0].set_title("1. Pixels Y (0-255)", fontsize=10, color=_INK)

    lim = max(1.0, float(np.abs(dct_coeffs).max()))
    div = plt.get_cmap("RdBu_r")
    n1 = TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)
    axes[1].imshow(dct_coeffs, cmap=div, norm=n1)
    _annotate_grid(axes[1], dct_coeffs, lambda v: f"{int(np.round(v))}", div, n1)   # int() avoids "-0"
    axes[1].set_title("2. DCT coefficients (after -128 shift)", fontsize=10, color=_INK)

    seq = plt.get_cmap("Blues")
    n2 = Normalize(0, float(qtable.max()))
    axes[2].imshow(qtable, cmap=seq, norm=n2)
    _annotate_grid(axes[2], qtable, lambda v: f"{v:d}", seq, n2)
    axes[2].set_title("3. Quantisation table Q", fontsize=10, color=_INK)

    qlim = max(1.0, float(np.abs(quantised).max()))
    n3 = TwoSlopeNorm(vmin=-qlim, vcenter=0, vmax=qlim)
    axes[3].imshow(quantised, cmap=div, norm=n3)
    _annotate_grid(axes[3], quantised, lambda v: f"{v:d}", div, n3)
    nz = int(np.count_nonzero(quantised))
    axes[3].set_title(f"4. round(DCT / Q): {nz} of 64 non-zero", fontsize=10, color=_INK)

    text_ax = fig.add_subplot(gs[1, :])
    text_ax.axis("off")
    last = max([i for i, v in enumerate(zigzag_values) if v != 0], default=0)
    zz_txt = ", ".join(str(int(v)) for v in zigzag_values[: last + 1])
    zz_txt += f", then {63 - last} zeros" if last < 63 else ""
    sym_txt = "  ".join(
        f"DC(diff={v})" if k == "DC" else "ZRL" if k == "ZRL" else "EOB" if k == "EOB" else f"({r},{s}):{v}"
        for k, r, s, v in rle_symbols)
    import textwrap
    text_ax.text(0.0, 0.95, "5. Zig-zag order:", fontsize=10, color=_INK, weight="bold", va="top")
    text_ax.text(0.0, 0.78, "\n".join(textwrap.wrap(zz_txt, 150)), fontsize=9, color=_INK, va="top", family="monospace")
    text_ax.text(0.0, 0.45, "6. Run-length symbols (run, size):value  ->  each is then Huffman-coded:",
                 fontsize=10, color=_INK, weight="bold", va="top")
    text_ax.text(0.0, 0.28, "\n".join(textwrap.wrap(sym_txt, 150)), fontsize=9, color=_INK, va="top", family="monospace")

    fig.suptitle(title, fontsize=12, color=_INK)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_jpeg_comparison(rows, output_path, crop=128):
    """
    rows: list of dicts {name, original (RGB uint8), decoded (RGB uint8), caption_orig, caption_jpeg}
    Each row: original | our JPEG (decoded by OpenCV) | centre crop original | centre crop JPEG.
    """
    from matplotlib.patches import Rectangle

    fig, axes = plt.subplots(len(rows), 4, figsize=(16, 4.3 * len(rows)),
                             gridspec_kw={"width_ratios": [1.5, 1.5, 1, 1]})
    axes = np.atleast_2d(axes)
    for r, row in enumerate(rows):
        H, W = row["original"].shape[:2]
        c = min(crop, H, W)
        y0, x0 = (H - c) // 2, (W - c) // 2
        panels = [
            (row["original"], row["caption_orig"], True),
            (row["decoded"], row["caption_jpeg"], True),
            (row["original"][y0:y0 + c, x0:x0 + c], f"original, centre {c}x{c} px", False),
            (row["decoded"][y0:y0 + c, x0:x0 + c], f"our JPEG, centre {c}x{c} px", False),
        ]
        for a, (img, cap, full) in zip(axes[r], panels):
            a.imshow(img, interpolation="nearest")
            a.set_title(cap, fontsize=8.5, color=_INK, loc="left")
            a.set_xticks([])
            a.set_yticks([])
            if full:
                a.add_patch(Rectangle((x0, y0), c, c, fill=False, edgecolor="white", linewidth=1.2))
                a.add_patch(Rectangle((x0, y0), c, c, fill=False, edgecolor=_INK, linewidth=0.6, linestyle="--"))
        axes[r][0].set_ylabel(row["name"], fontsize=10, color=_INK)
    fig.suptitle("Original vs our baseline JPEG (decoded by OpenCV). All sizes and PSNR MEASURED",
                 fontsize=12, color=_INK)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    fig.savefig(output_path, dpi=130)
    plt.close(fig)
    return output_path


# =========================================================================== Phase 4: training figures
# Validated reference categorical palette (dataviz skill), fixed order, never cycled.
_SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]   # slots 1-4, fixed order
TIER_COLOR = {"Weak": _SERIES[0], "Medium": _SERIES[1], "Strong": _SERIES[2]}


def _style(ax):
    ax.grid(True, color=_GRID, lw=0.6)
    ax.tick_params(colors=_INK_MUTED, labelsize=8)
    for s in ax.spines.values():
        s.set_color(_GRID)


def plot_tier_benchmark(rows, output_path):
    """rows: dicts from tier_benchmark.csv. Median bar + IQR whiskers, limited vs unlimited threads."""
    tiers = ["Weak", "Medium", "Strong"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    for ax, workload, title in zip(axes, ("infer_b1", "train_b8"),
                                   ("Drone inference, batch 1 (Phase 3 path)", "Drone training step, batch 8 (Phase 4 path)")):
        for j, limited in enumerate((True, False)):
            sel = {r["tier"]: r for r in rows if r["workload"] == workload and str(r["thread_limited"]) == str(limited)}
            xs = np.arange(3) + (j - 0.5) * 0.38
            med = [float(sel[t]["median_s_MEASURED"]) * 1000 for t in tiers]
            lo = [med[i] - float(sel[t]["q1_s_MEASURED"]) * 1000 for i, t in enumerate(tiers)]
            hi = [float(sel[t]["q3_s_MEASURED"]) * 1000 - med[i] for i, t in enumerate(tiers)]
            colors = [TIER_COLOR[t] for t in tiers]
            ax.bar(xs, med, width=0.34, color=colors, alpha=1.0 if limited else 0.45, edgecolor="white", linewidth=2,
                   yerr=[lo, hi], capsize=3, error_kw={"ecolor": _INK, "lw": 1})
            for x, m, t in zip(xs, med, tiers):
                ax.text(x, m * 1.02 + 2, f"{m:.0f}\n{sel[t]['threads']} thr", ha="center", va="bottom",
                        fontsize=7, color=_INK)
        ax.set_xticks(range(3))
        ax.set_xticklabels([f"{t}\n{c} blocks" for t, c in zip(tiers, (2, 4, 6))], fontsize=8.5, color=_INK)
        ax.set_ylabel("median time (ms)  [MEASURED]", fontsize=8.5, color=_INK_MUTED)
        ax.set_title(title, fontsize=10, color=_INK, loc="left")
        _style(ax)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
    from matplotlib.patches import Patch
    axes[0].legend(handles=[Patch(color=_INK_MUTED, alpha=1.0, label="limited threads (emulated hardware)"),
                            Patch(color=_INK_MUTED, alpha=0.45, label="all threads")],
                   fontsize=7.5, frameon=False, loc="upper left")
    fig.suptitle("Isolated per-tier drone compute: median of 20 runs, whiskers = IQR (MEASURED, this laptop's CPU)",
                 fontsize=10.5, color=_INK)
    fig.tight_layout()
    return _save(fig, output_path)


def plot_training_loss(runs, output_path, window=10):
    """runs: list of (label, rows) where rows have images_seen_total, tier, loss. One panel per run."""
    fig, axes = plt.subplots(1, len(runs), figsize=(4.6 * len(runs), 3.8), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (label, rows) in zip(axes, runs):
        for tier, color in TIER_COLOR.items():
            pts = [(int(r["images_seen_total"]), float(r["loss_MEASURED"])) for r in rows if r["tier"] == tier]
            if not pts:
                continue
            x, y = zip(*pts)
            ax.plot(x, y, color=color, lw=0.8, alpha=0.25)
            k = min(window, len(y))
            sm = np.convolve(y, np.ones(k) / k, mode="valid")
            ax.plot(x[k - 1:], sm, color=color, lw=2, label=f"{tier} (rolling mean of {k})")
        ax.set_title(label, fontsize=10, color=_INK, loc="left")
        ax.set_xlabel("training images processed (all drones)", fontsize=8.5, color=_INK_MUTED)
        _style(ax)
    axes[0].set_ylabel("BCE training loss per batch  [MEASURED]", fontsize=8.5, color=_INK_MUTED)
    axes[0].legend(fontsize=7.5, frameon=False)
    fig.suptitle("Training loss per drone (faint = each batch, bold = rolling mean)", fontsize=10.5, color=_INK)
    fig.tight_layout()
    return _save(fig, output_path)


def plot_staleness(runs, output_path, suptitle="Staleness distribution per tier (asynchronous runs)"):
    """runs: list of (label, rows) for ASYNC runs. Histogram of measured tau per tier (grouped bars)."""
    fig, axes = plt.subplots(1, len(runs), figsize=(5.2 * len(runs), 3.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (label, rows) in zip(axes, runs):
        taus = sorted({int(r["tau_MEASURED"]) for r in rows})
        xs = np.arange(len(taus))
        for j, (tier, color) in enumerate(TIER_COLOR.items()):
            sel = [int(r["tau_MEASURED"]) for r in rows if r["tier"] == tier]
            if not sel:
                continue
            frac = [sel.count(t) / len(sel) for t in taus]
            ax.bar(xs + (j - 1) * 0.27, frac, width=0.25, color=color, edgecolor="white", linewidth=1.5,
                   label=f"{tier} (n = {len(sel)}, mean tau {np.mean(sel):.2f})")
        ax.set_xticks(xs)
        ax.set_xticklabels([str(t) for t in taus], fontsize=8, color=_INK)
        ax.set_xlabel("staleness tau (server updates by other drones)  [MEASURED]", fontsize=8.5, color=_INK_MUTED)
        ax.set_title(label, fontsize=10, color=_INK, loc="left")
        ax.legend(fontsize=7.5, frameon=False)
        _style(ax)
    axes[0].set_ylabel("fraction of that drone's updates", fontsize=8.5, color=_INK_MUTED)
    fig.suptitle(suptitle, fontsize=10.5, color=_INK)
    fig.tight_layout()
    return _save(fig, output_path)


def plot_images_vs_time(curves, output_path, titles=None, suptitle=None, dashed_left=()):
    """curves: list of (label, measured [(images, t)], modeled [(images, t)]). Two panels, same y axis.
    dashed_left: labels whose LEFT-panel curve is not measured (drawn dashed; the label must say so)."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0), sharey=True)
    titles = titles or ("MEASURED wall-clock (one laptop, loopback network)",
                        "MODELED timeline (measured compute + modeled 6 Mbit/s air delay)")
    for ax, idx, title in zip(axes, (1, 2), titles):
        for j, ((label, *series), color) in enumerate(zip(curves, _SERIES)):
            pts = series[idx - 1]
            t = [p[1] / 60 for p in pts]
            n = [p[0] for p in pts]
            ax.plot(t, n, color=color, lw=2, label=label, ls="--" if (idx == 1 and label in dashed_left) else "-")
            ax.plot([t[-1]], [n[-1]], "o", color=color, ms=5, mec="white", mew=1.2)
            # finish times stacked bottom-right so they never overlap
            ax.text(0.98, 0.06 + 0.08 * (len(curves) - 1 - j), f"{label}: {n[-1]} images at {t[-1]:.1f} min",
                    transform=ax.transAxes, ha="right", fontsize=8, color=_INK,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=color, lw=1))
        ax.set_title(title, fontsize=9.5, color=_INK, loc="left")
        ax.set_xlabel("time since start (min)", fontsize=8.5, color=_INK_MUTED)
        _style(ax)
    axes[0].set_ylabel("training images processed by the server", fontsize=8.5, color=_INK_MUTED)
    axes[0].legend(fontsize=8, frameon=False, loc="upper left")
    fig.suptitle(suptitle or "Synchronous vs asynchronous split learning: images processed over time",
                 fontsize=10.5, color=_INK)
    fig.tight_layout()
    return _save(fig, output_path)


def plot_eval_comparison(groups, refs, output_path, metric="mAP_MEASURED", title_metric="mAP", title=None):
    """groups: list of (run label, {tier: value}); refs: {reference label: value} drawn as horizontal lines."""
    tiers = ["Weak", "Medium", "Strong"]
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    n = len(groups)
    w = 0.8 / n
    for j, ((label, vals), color) in enumerate(zip(groups, _SERIES)):
        xs = np.arange(3) + (j - (n - 1) / 2) * w
        ys = [vals.get(t, np.nan) for t in tiers]
        ax.bar(xs, ys, width=w * 0.92, color=color, edgecolor="white", linewidth=1.5, label=label)
        for x, y in zip(xs, ys):
            ax.text(x, y + 0.005, f"{y:.3f}", ha="center", va="bottom", fontsize=6.8, color=_INK)
    for k, (label, v) in enumerate(refs.items()):      # references go in the legend (lines are too close to label)
        ax.axhline(v, color=_INK_MUTED, lw=1.2, ls=("--", ":")[k % 2], label=f"{label}: {v:.3f}")
    ax.set_xticks(range(3))
    ax.set_xticklabels([f"{t} drone's model" for t in tiers], fontsize=8.5, color=_INK)
    ax.set_ylabel(f"val {title_metric} (450 images)  [MEASURED]", fontsize=8.5, color=_INK_MUTED)
    ax.set_ylim(0, max(max(v.values()) for _, v in groups) * 1.30)
    ax.legend(fontsize=7.5, frameon=False, ncol=3, loc="upper left")
    _style(ax)
    ax.set_title(title or f"Validation {title_metric} per run and tier, with untrained and chance-level references",
                 fontsize=10, color=_INK, loc="left")
    fig.tight_layout()
    return _save(fig, output_path)
