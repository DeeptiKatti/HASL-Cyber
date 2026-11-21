"""
hasl/viz/plots.py

All plotting for the project. Figures are SAVED to files only.
(Moved from src/graphs.py.)

Fix: the old plot_pso_network() called plt.show(), which blocks the program
until the window is closed (and would hang the backend). We use the
non-interactive "Agg" backend and only savefig().
"""

import os

import numpy as np

import matplotlib

matplotlib.use("Agg")  # no GUI windows, ever
import matplotlib.pyplot as plt  # noqa: E402


def plot_pso_network(drone_positions, route, base_station, output_path):
    """Plot all drones, the Base Station, and the selected route; save to output_path."""
    fig, ax = plt.subplots(figsize=(8, 8))

    for drone, pos in drone_positions.items():
        ax.scatter(pos[0], pos[1], s=80)
        ax.text(pos[0] + 5, pos[1] + 5, drone, fontsize=8)

    ax.scatter(base_station[0], base_station[1], marker="*", s=300, label="Base Station")
    ax.text(base_station[0] + 5, base_station[1] + 5, "Base Station", fontsize=10, fontweight="bold")

    for i in range(len(route) - 1):
        p1 = base_station if route[i] == "Base_Station" else drone_positions[route[i]]
        p2 = base_station if route[i + 1] == "Base_Station" else drone_positions[route[i + 1]]
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], linewidth=2)

    ax.set_title("Selected Communication Route")
    ax.set_xlabel("X Position (m)")
    ax.set_ylabel("Y Position (m)")
    ax.grid(True)
    ax.legend()

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


# =========================================================================== Phase 1: JPEG figures
_INK = "#1F2328"        # primary text
_INK_MUTED = "#57606A"  # secondary text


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
