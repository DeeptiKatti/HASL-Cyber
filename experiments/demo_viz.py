"""
experiments/demo_viz.py   (jury demo: animated 2D replay of ONE logged mission)

Reads ONLY the logs of a finished mission (nothing is recomputed, nothing is written to the logs):
  mission_log.csv   per source: tier, cut, route, PDR, delay, energy, packets, top-1 match, image_id
  hop_log.csv       per node per message: packets kept after each hop, battery start / end
  swarm_state.json  drone positions + tiers (the only file that stores positions); checked against the
                    logged hop distances. Idle drones' battery is taken from it only if its batteries
                    match the logged end values of this run, otherwise "n/a".
Settings that are not results (area, Base Station position, comm range, image folder) come from
configs/default.yaml. The 224x224 inset is re-made from the DOTA image named in the log (same PIL
resize as the mission); if the dataset is not on this machine the inset says "n/a".

Run:
    python -m experiments.demo_viz                                    # latest run in outputs/demo/
    python -m experiments.demo_viz --logs-dir outputs/logs --run-id 20261121_175803_udp
    python -m experiments.demo_viz --save outputs/demo/mission_replay.mp4   (.gif if no video writer)
    python -m experiments.demo_viz --frame outputs/demo/frame.png             (one still frame)
"""

import argparse
import json
import math
import os
import shutil
import sys

import numpy as np
import pandas as pd
from PIL import Image

from hasl.config import PROJECT_ROOT, load_config

BS = "Base_Station"
TIER_STYLE = {  # colour (Okabe-Ito, colour-blind safe) AND marker shape, so it also works in black-and-white
    "Weak": ("#E69F00", "^"),
    "Medium": ("#56B4E9", "s"),
    "Strong": ("#009E73", "D"),
}
ROUTE_COLOUR = "#D55E00"
FS = 13            # base font size (every font >= 12 pt)
INTRO, HOP, HOLD, FAIL = 14, 20, 30, 36   # frames per phase (at speed 1: 20 fps)
BASE_FPS = 20


# ============================================================================ loading
def resolve(path):
    if os.path.isabs(path) or os.path.exists(path):
        return os.path.abspath(path)
    return os.path.join(PROJECT_ROOT, path)


def num(x):
    """Logged value -> float, or None if empty / not a number."""
    try:
        v = float(x)
        return None if math.isnan(v) else v
    except (TypeError, ValueError):
        return None


def load_run(logs_dir, run_id, cfg):
    m_path, h_path, s_path = (os.path.join(logs_dir, f) for f in ("mission_log.csv", "hop_log.csv", "swarm_state.json"))
    for p in (m_path, s_path):
        if not os.path.exists(p):
            sys.exit(f"Missing {p}. Run a demo mission first: python -m experiments.run_mission --demo --sources 3")
    missions = pd.read_csv(m_path, dtype=str, keep_default_na=False)
    hops = pd.read_csv(h_path, dtype=str, keep_default_na=False) if os.path.exists(h_path) else pd.DataFrame()
    runs = list(dict.fromkeys(missions["run_id"]))          # file order = append order
    run_id = run_id or runs[-1]
    if run_id not in runs:
        sys.exit(f"run_id {run_id} not in {m_path}. Available: {', '.join(runs)}")
    rows = missions[missions["run_id"] == run_id].to_dict("records")
    hrows = hops[hops["run_id"] == run_id] if len(hops) else hops
    with open(s_path, encoding="utf-8") as f:
        state = json.load(f)["drones"]
    warnings = []

    n_logged = int(rows[0]["n_drones"])
    if n_logged != len(state):
        warnings.append(f"swarm_state.json has {len(state)} drones, the run logged {n_logged}")
    pos = {n: tuple(d["pos"]) for n, d in state.items()}
    pos[BS] = tuple(cfg["swarm"]["base_station_pos"])
    tiers = {n: d["tier"] for n, d in state.items()}

    # positions check: distances from swarm_state.json must reproduce the logged hop distances (2 dp)
    for r in rows:
        if not r["route"]:
            continue
        route = r["route"].split("->")
        if any(n not in pos for n in route):
            warnings.append(f"{r['source']}: route nodes missing from swarm_state.json")
            continue
        logged = [float(x) for x in r["hop_distances_m_MODELED"].split(";")]
        calc = [math.dist(pos[a], pos[b]) for a, b in zip(route[:-1], route[1:])]
        if any(abs(a - b) > 0.01 for a, b in zip(logged, calc)):
            warnings.append(f"{r['source']}: positions in swarm_state.json do not match the logged hop distances")

    # per-source hop data (hop_log): packets after each hop
    per_hop = {}
    for r in rows:
        h = hrows[hrows["source"] == r["source"]] if len(hrows) else hrows
        if len(h):
            h = h.assign(_k=h["hop_index"].astype(int)).sort_values("_k")
        per_hop[r["source"]] = h.to_dict("records") if len(h) else []

    # batteries: drones on a route from hop_log (batteries only go down -> start = max, end = min)
    bat = {n: None for n in state}
    if len(hrows):
        for node, g in hrows[hrows["role"] != "bs"].groupby("node"):
            s = [num(x) for x in g["battery_start_pct_MODELED"] if num(x) is not None]
            e = [num(x) for x in g["battery_end_pct_MODELED"] if num(x) is not None]
            if s and e:
                bat[node] = (max(s), min(e))
    used = {n for n, v in bat.items() if v is not None}
    state_matches = bool(used) and all(abs(state[n]["battery_pct"] - bat[n][1]) < 5e-4 for n in used if n in state)
    for n in state:
        if bat[n] is None and state_matches:
            bat[n] = (state[n]["battery_pct"], state[n]["battery_pct"])     # idle in this run: no energy spent
    if not state_matches:
        warnings.append("swarm_state.json is not from this run -> batteries of idle drones shown as n/a")
    return dict(run_id=run_id, rows=rows, per_hop=per_hop, pos=pos, tiers=tiers, bat=bat, warnings=warnings,
                transport=rows[0]["transport"], n_drones=n_logged, logs_dir=logs_dir)


def input_image(cfg, image_id):
    """224x224 model input, same PIL resize as experiments.run_mission.image_uint8_224; None if not on disk."""
    path = os.path.join(cfg["paths"]["val_images"], image_id)
    if not image_id or not os.path.isfile(path):
        return None
    return np.asarray(Image.open(path).convert("RGB").resize((224, 224), Image.BILINEAR), dtype=np.uint8)


# ============================================================================ timeline
def build_timeline(run):
    """List of (source_index, phase, hop, t) per frame. phase: intro | hop | hold | fail."""
    frames = []
    for i, r in enumerate(run["rows"]):
        if r["error"] or not r["route"]:
            frames += [(i, "fail", 0, 0.0)] * FAIL
            continue
        frames += [(i, "intro", 0, 0.0)] * INTRO
        n_hops = len(r["route"].split("->")) - 1
        for k in range(n_hops):
            frames += [(i, "hop", k, (j + 1) / HOP) for j in range(HOP)]
        frames += [(i, "hold", n_hops, 1.0)] * HOLD
    return frames


# ============================================================================ drawing
def fmt(x, nd, unit=""):
    v = num(x)
    return "n/a" if v is None else f"{v:.{nd}f}{unit}"


def _overlap(a, b):
    """Overlap area of two (x0, y0, x1, y1) boxes in pixels."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return w * h if w > 0 and h > 0 else 0.0


def place_labels(ax, pos, area):
    """Put each node label on the side of its marker with the most free space: greedy, Base Station first;
    a candidate is scored by its overlap (pixels) with other markers, labels already placed and the plot edges."""
    fig = ax.figure
    ax.apply_aspect()
    renderer = fig.canvas.get_renderer()
    to_px = ax.transData.transform
    W, H = area
    x0, y0 = to_px((0, 0))
    x1, y1 = to_px((W, H))
    frame = (x0, y0, x1, y1)

    def marker_box(n):
        cx, cy = to_px(pos[n])
        r = 20 if n == BS else 11          # half marker size in px (+ margin)
        return (cx - r, cy - r, cx + r, cy + r)

    markers = {n: marker_box(n) for n in pos}
    placed = []
    order = [BS] + [n for n in pos if n != BS] if BS in pos else list(pos)
    for n in order:
        g = 13 if n == BS else 7                                  # gap to the marker, points
        cands = [((g, g * .6), "left", "bottom"), ((g, -g * .6), "left", "top"),
                 ((-g, g * .6), "right", "bottom"), ((-g, -g * .6), "right", "top"),
                 ((0, g + 3), "center", "bottom"), ((0, -g - 3), "center", "top"),
                 ((g + 2, 0), "left", "center"), ((-g - 2, 0), "right", "center")]
        best = None
        for k, (off, ha, va) in enumerate(cands):
            kw = dict(fontsize=13, fontweight="bold") if n == BS else dict(fontsize=12)
            t = ax.annotate("Base Station" if n == BS else n.replace("Drone_", "D"), pos[n], xytext=off,
                            textcoords="offset points", ha=ha, va=va, zorder=6, **kw)
            e = t.get_window_extent(renderer)
            box = (e.x0 - 2, e.y0 - 1, e.x1 + 2, e.y1 + 1)
            area_box = (box[2] - box[0]) * (box[3] - box[1])
            inside = _overlap(box, frame)
            score = sum(_overlap(box, mb) for m, mb in markers.items() if m != n)
            score += sum(_overlap(box, pb) for pb in placed) + 3 * (area_box - inside) + 0.01 * k
            if best is None or score < best[0]:
                if best is not None:
                    best[1].remove()
                best = (score, t, box)
            else:
                t.remove()
        placed.append(best[2])


class Replay:
    def __init__(self, run, cfg):
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D

        self.run, self.cfg = run, cfg
        self.frames = build_timeline(run)
        self.images = {r["source"]: input_image(cfg, r["image_id"]) for r in run["rows"]}
        pos, tiers = run["pos"], run["tiers"]
        R = cfg["radio"]["comm_range_m"]
        W, H = cfg["swarm"]["area_m"]
        plt.rcParams.update({"font.size": FS, "text.color": "black", "axes.labelcolor": "black",
                             "xtick.color": "black", "ytick.color": "black", "axes.titlecolor": "black"})
        self.fig = fig = plt.figure(figsize=(16, 9), dpi=100, facecolor="white")
        fig.suptitle("HEAR-ViT swarm mission replay", fontsize=22, fontweight="bold", y=0.99)
        fig.text(0.5, 0.925, f"run {run['run_id']}  |  {run['n_drones']} drones  |  {run['transport'].upper()}  |  "
                 f"logs: {os.path.relpath(run['logs_dir'], PROJECT_ROOT)}", ha="center", fontsize=13)

        # ---------------------------------------------------------------- map
        ax = self.ax = fig.add_axes([0.05, 0.135, 0.41, 0.755])
        ax.set_xlim(-10, W + 10)
        ax.set_ylim(-10, H + 10)
        ax.set_aspect("equal")
        ax.set_xlabel("x (m)", fontsize=13)
        ax.set_ylabel("y (m)", fontsize=13)
        ax.tick_params(labelsize=12)
        ax.add_patch(plt.Rectangle((0, 0), W, H, fill=False, lw=1.2, ec="black"))
        names = list(pos)
        self.node_art = {}                       # node -> marker artist (route nodes get a bold outline)
        for a_i, a in enumerate(names):
            for b in names[a_i + 1:]:
                if math.dist(pos[a], pos[b]) <= R:
                    ax.plot(*zip(pos[a], pos[b]), color="#C8C8C8", lw=0.8, zorder=1)
        for n, p in pos.items():
            if n != BS:
                ax.add_patch(plt.Circle(p, R, fill=False, lw=0.6, ec="#B0B0B0", alpha=0.35, zorder=0))
        for n, p in pos.items():
            if n == BS:
                self.node_art[n], = ax.plot(*p, marker="*", ms=26, color="black", mec="black", mew=1.0, zorder=5)
            else:
                c, mk = TIER_STYLE.get(tiers[n], ("grey", "o"))
                self.node_art[n], = ax.plot(*p, marker=mk, ms=13, color=c, mec="black", mew=1.2, zorder=5)
        place_labels(ax, pos, (W, H))
        self.route_line, = ax.plot([], [], color=ROUTE_COLOUR, lw=5, alpha=0.9, solid_capstyle="round", zorder=3)
        self.src_ring, = ax.plot([], [], marker="o", ms=26, mfc="none", mec=ROUTE_COLOUR, mew=3, zorder=4)
        self.packet, = ax.plot([], [], marker="o", ms=15, color="black", mec="white", mew=2, zorder=8)
        self.counter = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top", fontsize=14, fontweight="bold",
                               bbox=dict(fc="white", ec="black", alpha=0.9), zorder=9)
        handles = [Line2D([], [], ls="", marker=mk, ms=12, color=c, mec="black", label=t)
                   for t, (c, mk) in TIER_STYLE.items()]
        handles += [Line2D([], [], ls="", marker="*", ms=18, color="black", label="Base Station"),
                    Line2D([], [], color=ROUTE_COLOUR, lw=5, label="PSO route"),
                    Line2D([], [], ls="", marker="o", ms=12, color="black", label="data packet"),
                    Line2D([], [], color="#C8C8C8", lw=1.5, label=f"link (<= {R:g} m)")]
        fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.03, 0.0), ncol=7, fontsize=12,
                   frameon=False, handletextpad=0.4, columnspacing=1.2)

        # ---------------------------------------------------------------- batteries
        drones = sorted((n for n in pos if n != BS), key=lambda n: int(n.split("_")[1]))
        self.drones = drones
        bx = self.bx = fig.add_axes([0.545, 0.50, 0.25, 0.35])
        bx.set_title("Battery %  start -> end  (MODELED)", fontsize=14, fontweight="bold", loc="left")
        y = np.arange(len(drones))[::-1]
        self.ylabels = []
        for yi, n in zip(y, drones):
            c, _ = TIER_STYLE.get(tiers[n], ("grey", "o"))
            b = run["bat"][n]
            if b is None:
                txt = "n/a"
            else:
                bx.barh(yi, b[1], color=c, ec="black", lw=0.6, height=0.7)
                bx.plot([b[0], b[0]], [yi - 0.4, yi + 0.4], color="black", lw=1.5)
                d = f"{b[1] - b[0]:+.2f}"
                txt = f"{b[0]:.2f} -> {b[1]:.2f} ({'0.00' if d in ('+0.00', '-0.00') else d})"
            bx.text(101, yi, txt, va="center", fontsize=12, clip_on=False)
        bx.set_yticks(y)
        bx.set_yticklabels(drones, fontsize=12)
        bx.set_xlim(0, 100)
        bx.set_ylim(-0.6, len(drones) - 0.4)
        bx.tick_params(axis="x", labelsize=12)
        bx.set_xlabel("battery % (bar = end, tick = start)", fontsize=12)
        self.ylabels = dict(zip(drones, bx.get_yticklabels()))

        # ---------------------------------------------------------------- info panel + inset
        self.info = fig.text(0.50, 0.42, "", va="top", ha="left", fontsize=14, family="monospace", linespacing=1.45)
        self.ix = fig.add_axes([0.795, 0.05, 0.19, 0.32])
        self.ix.set_xticks([])
        self.ix.set_yticks([])
        self.ix_title = self.ix.set_title("", fontsize=12)
        self.ix_img = None
        self.ix_text = self.ix.text(0.5, 0.5, "", ha="center", va="center", fontsize=12, transform=self.ix.transAxes)
        self.ix_result = fig.text(0.89, 0.015, "", ha="center", fontsize=13, fontweight="bold")
        if run["warnings"]:
            fig.text(0.50, 0.19, "note:\n" + "\n".join(w.replace(" -> ", "\n  -> ") for w in run["warnings"]),
                     va="top", fontsize=12, color="black")
        self._shown_src = None

    # ------------------------------------------------------------------ per-frame update
    def _show_source(self, r):
        route = r["route"].split("->") if r["route"] else []
        for n, art in self.node_art.items():     # bold black outline = nodes of the current route (B/W safe)
            on = n in route
            art.set_markeredgewidth((3.0 if n == BS else 3.2) if on else (1.0 if n == BS else 1.2))
            art.set_markersize((30 if n == BS else 16) if on else (26 if n == BS else 13))
        for n, lab in self.ylabels.items():
            lab.set_fontweight("bold" if n in route else "normal")
        img = self.images[r["source"]]
        if self.ix_img is not None:
            self.ix_img.remove()
            self.ix_img = None
        if img is not None:
            self.ix_img = self.ix.imshow(img)
            self.ix_text.set_text("")
        else:
            self.ix_text.set_text("input image n/a\n(DOTA image not\non this machine)")
        self.ix_title.set_text(f"{r['source']} input 224x224\n{r['image_id'] or 'n/a'}")

    def update(self, f):
        i, phase, k, t = self.frames[f]
        r = self.run["rows"][i]
        if self._shown_src != r["source"]:
            self._show_source(r)
            self._shown_src = r["source"]
        pos = self.run["pos"]
        n_src = len(self.run["rows"])
        header = f"Source {i + 1}/{n_src}: {r['source']}"
        if phase == "fail":
            self.route_line.set_data([], [])
            self.packet.set_data([], [])
            if r["source"] in pos:
                self.src_ring.set_data([pos[r["source"]][0]], [pos[r["source"]][1]])
            self.counter.set_text("")
            self.info.set_text(f"{header}\nTier : {r['tier']}\n\nFAILED: {r['error'] or 'no ACK logged'}")
            self.ix_result.set_text("")
            return
        route = r["route"].split("->")
        xs, ys = zip(*(pos[n] for n in route))
        self.route_line.set_data(xs, ys)
        self.src_ring.set_data([xs[0]], [ys[0]])
        a, b = (route[k], route[min(k + 1, len(route) - 1)]) if phase == "hop" else (route[k], route[k])
        p = np.array(pos[a]) + t * (np.array(pos[b]) - np.array(pos[a]))
        self.packet.set_data([p[0]], [p[1]])

        n_pk = r["n_packets"] or "n/a"
        hop_rows = self.run["per_hop"][r["source"]]
        arrived = phase == "hold"
        reached = k + 1 if (phase == "hop" and t >= 1.0) else k     # hop_index of the node the packet is at
        lines = [f"packets received at BS: {r['packets_received_bs_MEASURED'] if arrived else 0} / {n_pk}"]
        if phase != "intro" and hop_rows:
            at = next((h for h in hop_rows if int(h["hop_index"]) == reached), None)
            if at is not None and at["role"] == "relay":
                lines.append(f"kept at {at['node']}: {at['packets_kept_MEASURED']} / {n_pk}")
            elif at is not None and at["role"] == "source":
                lines.append(f"sent by {at['node']}: {at['packets_tx_MEASURED']}")
        elif phase == "intro":
            lines.append(f"{r['source']}: ClientViT runs {r['vit_blocks']} blocks")
        self.counter.set_text("\n".join(lines))

        pdr = num(r["packet_delivery_ratio_MEASURED"])
        top1 = r["top1_matches_full_MEASURED"]
        self.info.set_text(
            f"{header}\n"
            f"Tier   : {r['tier']}\n"
            f"Cut    : {r['vit_blocks']} of {self.cfg['model']['total_blocks']} ViT blocks on drone\n"
            f"Route  : {' -> '.join(n.replace('Drone_', 'D').replace(BS, 'BS') for n in route)}\n"
            f"Delay  : {fmt(r['e2e_delay_s_MODELED'], 3, ' s')}  (e2e, MODELED)\n"
            f"Energy : {fmt(r['energy_total_J_MODELED'], 2, ' J')}  (total, MODELED)\n"
            f"PDR    : {'n/a' if pdr is None else f'{100 * pdr:.2f} %'}  (MEASURED)")
        if arrived:
            res = {"True": "MATCH", "False": "MISMATCH"}.get(top1, "n/a")
            self.ix_result.set_text(f"BS top-1 vs full ViT: {res}")
        else:
            self.ix_result.set_text("BS top-1 vs full ViT: ...")

    def key_frame(self):
        """Frame where the first delivered packet has just arrived at the BS (most information on screen)."""
        return next((j for j, fr in enumerate(self.frames) if fr[1] == "hold"), len(self.frames) - 1)


# ============================================================================ output
def save_video(rp, path, fps):
    """Render into a private temp file, then move it into place in one step (os.replace), so two renders
    of the same path (e.g. two UI sessions) can never interleave their bytes into one corrupt file."""
    import time
    final = os.path.abspath(path)
    os.makedirs(os.path.dirname(final) or ".", exist_ok=True)
    root, ext = os.path.splitext(final)
    tmp = f"{root}.partial-{os.getpid()}{ext}"
    written = _write_video(rp, tmp, fps)
    target = os.path.splitext(final)[0] + os.path.splitext(written)[1]     # .gif if the GIF fallback was used
    for attempt in range(10):                    # Windows: the target may be open in a player for a moment
        try:
            os.replace(written, target)
            return target
        except PermissionError:
            time.sleep(0.5)
    raise PermissionError(f"could not replace {target} (is it open in a video player?); new replay left at {written}")


def _write_video(rp, path, fps):
    import matplotlib.animation as animation
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    import matplotlib
    n = len(rp.frames)
    try:                                         # bundled ffmpeg (pip imageio-ffmpeg) -> browser-playable H.264
        import imageio_ffmpeg
        matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        pass
    if path.lower().endswith(".mp4") and animation.writers.is_available("ffmpeg"):
        try:                                     # frames straight from the canvas (fast), encoded as H.264
            import imageio_ffmpeg
            rp.update(0)
            rp.fig.canvas.draw()
            h, w = np.asarray(rp.fig.canvas.buffer_rgba()).shape[:2]
            gen = imageio_ffmpeg.write_frames(path, (w, h), fps=fps, codec="libx264", pix_fmt_in="rgba",
                                              pix_fmt_out="yuv420p", bitrate="4000k", macro_block_size=2,
                                              output_params=["-movflags", "+faststart"])
            gen.send(None)
            for f in range(n):
                rp.update(f)
                rp.fig.canvas.draw()
                gen.send(np.ascontiguousarray(np.asarray(rp.fig.canvas.buffer_rgba())))
            gen.close()
            print("MP4 written with ffmpeg (H.264)")
            return path
        except Exception as e:                   # fall back to the OpenCV writer below
            print(f"ffmpeg writer failed ({e}) -> trying OpenCV")
    if path.lower().endswith(".mp4"):
        try:                                     # no ffmpeg: OpenCV can still write an .mp4 (mp4v codec)
            import cv2
            rp.update(0)
            rp.fig.canvas.draw()
            h, w = np.asarray(rp.fig.canvas.buffer_rgba()).shape[:2]
            vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            if vw.isOpened():
                for f in range(n):
                    rp.update(f)
                    rp.fig.canvas.draw()
                    vw.write(cv2.cvtColor(np.asarray(rp.fig.canvas.buffer_rgba()), cv2.COLOR_RGBA2BGR))
                vw.release()
                print("ffmpeg not found -> MP4 written with OpenCV (mp4v codec)")
                return path
            vw.release()
        except ImportError:
            pass
        path = os.path.splitext(path)[0] + ".gif"
        print(f"no MP4 writer available -> saving GIF instead: {path}")
    anim = animation.FuncAnimation(rp.fig, rp.update, frames=n, blit=False)
    anim.save(path, writer=animation.PillowWriter(fps=fps))
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description="Animated 2D replay of one logged HEAR-ViT mission.")
    ap.add_argument("--logs-dir", default="outputs/demo", help="folder with mission_log.csv, hop_log.csv, "
                    "swarm_state.json (default outputs/demo)")
    ap.add_argument("--run-id", help="run to replay (default: latest run in the folder)")
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed factor (default 1.0)")
    ap.add_argument("--save", help="write the animation to this .mp4 (or .gif) instead of opening a window")
    ap.add_argument("--frame", help="also save one still frame (PNG) here")
    args = ap.parse_args(argv)

    cfg = load_config()
    run = load_run(resolve(args.logs_dir), args.run_id, cfg)
    print(f"Replaying run {run['run_id']} from {run['logs_dir']} ({len(run['rows'])} sources)")
    for w in run["warnings"]:
        print(f"NOTE: {w}")
    missing = [r["image_id"] for r in run["rows"] if input_image(cfg, r["image_id"]) is None]
    if missing:
        print(f"NOTE: input image not found under {cfg['paths']['val_images']} -> inset shows n/a "
              f"({', '.join(m or '?' for m in missing)})")

    headless = bool(args.save or args.frame)
    import matplotlib
    if headless:
        matplotlib.use("Agg")
    rp = Replay(run, cfg)
    fps = max(1, round(BASE_FPS * args.speed))

    if args.frame:
        os.makedirs(os.path.dirname(os.path.abspath(resolve_out(args.frame))), exist_ok=True)
        rp.update(rp.key_frame())
        rp.fig.savefig(resolve_out(args.frame), dpi=100, facecolor="white")
        print(f"frame saved: {resolve_out(args.frame)}")
    if args.save:
        out = save_video(rp, resolve_out(args.save), fps)
        print(f"replay saved: {out}  ({len(rp.frames)} frames, {fps} fps)")
    if not headless:
        import matplotlib.animation as animation
        import matplotlib.pyplot as plt
        rp._anim = animation.FuncAnimation(rp.fig, rp.update, frames=len(rp.frames), interval=1000 / fps,
                                           repeat=True, blit=False)
        plt.show()
    return 0


def resolve_out(path):
    return path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)


if __name__ == "__main__":
    sys.exit(main())
