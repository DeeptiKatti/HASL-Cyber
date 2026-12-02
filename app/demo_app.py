"""
app/demo_app.py   (local demo UI for the jury; works offline)

Shows ONLY values read from outputs/demo/ logs and existing figures in outputs/figures/.
Nothing is computed here except averages / unit changes of logged values.

Run:
    hasl-env\\Scripts\\streamlit run app/demo_app.py
"""

import os
import subprocess
import sys
import threading
from datetime import datetime

import pandas as pd
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEMO = os.path.join(ROOT, "outputs", "demo")
FIGS = os.path.join(ROOT, "outputs", "figures")
MISSION_LOG = os.path.join(DEMO, "mission_log.csv")
REPLAY = os.path.join(DEMO, "mission_replay_ui.mp4")
REPLAY_TAG = REPLAY + ".run_id"            # which run the UI replay was made from
VENV_PY = os.path.join(ROOT, "hasl-env", "Scripts", "python.exe")
PY = VENV_PY if os.path.isfile(VENV_PY) else sys.executable

FIGURES = [   # (file, title, one-line takeaway) - shown in this order
    ("fig_4_2_7_pdr_tcp_vs_udp.png", "PDR: TCP vs UDP",
     "TCP recovery delivers 100% of packets; UDP stays at about 91-92%."),
    ("fig_4_2_11_energy_vs_nodes.png", "Energy vs swarm size",
     "Average energy per drone stays at about 17-20 J as the swarm grows; relay drones carry more load."),
    ("fig_4_2_9_delay_vs_nodes.png", "Delay vs swarm size",
     "Modeled delay stays at about 1.6-1.8 s per image from 3 to 15 drones."),
]
MORE_FIGURES = [   # inside the collapsed "More results" expander
    ("fig_baselines.png", "HEAR-ViT vs baselines at N = 15 drones, TCP: data, delay, energy, battery drop "
                          "(mean ± std over seeds)."),
    ("fig_routing_stress.png", "Routing stress test: PSO vs Dijkstra, route quality and search time at N = 50 and 100."),
]

st.set_page_config(page_title="HEAR-ViT demo", page_icon=None, layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
.stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] { background: #ffffff; }
[data-testid="stSidebar"] { background: #f3f5f8; }
.stApp, .stApp p, .stApp li, .stApp label, .stApp span, .stApp td, .stApp th,
.stApp h1, .stApp h2, .stApp h3, [data-testid="stMetricValue"], [data-testid="stMetricLabel"] { color: #111 !important; }
html, body, .stApp p, .stApp li, .stApp label { font-size: 20px; }
.stApp h1 { font-size: 2.4rem; }
.stApp h2 { font-size: 1.8rem; }
.stApp table td, .stApp table th { font-size: 20px !important; }
.stApp th { background: #eef1f5; }
[data-testid="stMetricValue"], [data-testid="stMetricValue"] * { font-size: 2.8rem !important; font-weight: 700; }
.stAppDeployButton, [data-testid="stAppDeployButton"] { display: none; }
.app-sub { font-size: 1.2rem; color: #4b5563; margin: -0.8rem 0 0.6rem 0; }
[data-testid="stMainBlockContainer"], .block-container { padding-top: 2.5rem; }
.stApp h2 { margin-top: 0.8rem; }
.run-label { font-size: 1.45rem; font-weight: 600; color: #111; margin-top: 0.3rem; }
.run-id { font-size: 0.95rem; color: #6b7280; margin-bottom: 0.6rem; }
[data-testid="stMetricLabel"] p { font-size: 1.1rem; }
.stTabs [data-baseweb="tab"] p { font-size: 1.3rem; font-weight: 600; }
</style>
""", unsafe_allow_html=True)


# ============================================================================ helpers
def num(x):
    try:
        v = float(x)
        return None if v != v else v
    except (TypeError, ValueError):
        return None


def f2(v, scale=1.0):
    v = num(v)
    return "n/a" if v is None else f"{v * scale:.2f}"


def tick(x):
    return {"True": "✓", "False": "✗"}.get(str(x), "n/a")


def load_log():
    if not os.path.isfile(MISSION_LOG):
        return None
    return pd.read_csv(MISSION_LOG, dtype=str, keep_default_na=False)


def runs_in_order(log):
    return list(dict.fromkeys(log["run_id"]))                # file order = append order


@st.cache_resource
def replay_lock():
    """Shared by every session of this server: only one replay render may write the .mp4 at a time."""
    return threading.Lock()


def run_cmd(args, timeout=900):
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONIOENCODING="utf-8")
    try:
        p = subprocess.run([PY, *args], cwd=ROOT, env=env, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=timeout)
        return p.returncode, (p.stdout or "") + (("\n--- stderr ---\n" + p.stderr) if p.stderr.strip() else "")
    except subprocess.TimeoutExpired as e:
        return -1, f"timed out after {timeout} s\n{e.stdout or ''}"
    except OSError as e:
        return -1, f"could not start {PY}: {e}"


def show_result(key):
    res = st.session_state.get(key)
    if not res:
        return
    title, code, out = res
    if code == 0:
        st.success(f"{title}: finished OK")
    else:
        st.error(f"{title}: FAILED (exit code {code}). Last lines:\n\n" +
                 "\n".join(out.strip().splitlines()[-8:]))
    with st.expander("Console output", expanded=False):
        st.code(out or "(no output)", language=None)


def run_label(rid, transport):
    """'TCP run - 02 Dec, 00:59' from a run_id like 20261202_005909_tcp (falls back to the raw id)."""
    try:
        t = datetime.strptime(rid[:15], "%Y%m%d_%H%M%S")
        return f"{transport.upper()} run - {t.strftime('%d %b, %H:%M')}"
    except ValueError:
        return f"{transport.upper()} run"


def show_df(df, widths=None):
    """Read-only table: no index column, one-line cells, given column widths (px), ticks centred.
    st.table (not st.dataframe) so the CSS projector font sizes apply."""
    widths = widths or {}
    sty = df.reset_index(drop=True).style.hide(axis="index").set_properties(**{"white-space": "nowrap"})
    for c, w in widths.items():
        if c in df.columns:
            sty = sty.set_properties(subset=[c], **{"min-width": f"{w}px"})
    if "Top-1 match" in df.columns:
        sty = sty.set_properties(subset=["Top-1 match"], **{"text-align": "center !important"})
    st.table(sty)


def show_run_heading(rid, transport):
    st.markdown(f"<div class='run-label'>{run_label(rid, transport)}</div>"
                f"<div class='run-id'>run_id {rid}</div>", unsafe_allow_html=True)


def mean_of(rows, col, scale=1.0):
    xs = [num(v) * scale for v in rows[col] if num(v) is not None]
    return f"{sum(xs) / len(xs):.2f}" if xs else "n/a"


def total(rows, col):
    xs = [num(v) for v in rows[col]]
    return None if any(x is None for x in xs) else int(sum(xs))


def compare_text(tcp, udp):
    """One caption built only from the logged values of the two runs shown (no judgement on delay / energy)."""
    parts = []
    key = lambda r: {s: (rt, im) for s, rt, im in zip(r["source"], r["route"], r["image_id"])}
    parts.append("Same sources, routes and images in both runs." if key(tcp) == key(udp)
                 else "Note: the two runs do not have the same sources / routes / images.")
    for name, r in (("UDP", udp), ("TCP", tcp)):
        rec, sent = total(r, "packets_received_bs_MEASURED"), total(r, "n_packets")
        if rec is None or sent is None:
            continue
        s = f"{name}: {rec} of {sent} packets reached the Base Station"
        miss = total(r, "missing_packets_at_bs_MEASURED")
        if miss:
            s += f" ({miss} missing)"
        rtx = total(r, "retransmissions_MEASURED")
        if rtx:
            s += f", after {rtx} retransmissions"
        parts.append(s + ".")
    diff = []
    for name, r in (("TCP", tcp), ("UDP", udp)):
        for _, x in r.iterrows():
            if x["top1_matches_full_MEASURED"] == "False":
                hops = len(x["route"].split("->")) - 1 if x["route"] else None
                diff.append(f"{name} {x['source']}" + (f" ({hops}-hop route)" if hops else ""))
    parts.append("Top-1 differs from the full ViT for: " + ", ".join(diff) + "." if diff
                 else "Top-1 matches the full ViT for every source in both runs.")
    return " ".join(parts)


def mp4_codec(path):
    with open(path, "rb") as f:
        data = f.read()
    for c in (b"avc1", b"mp4v", b"hev1", b"hvc1"):
        if c in data:
            return c.decode()
    return "unknown"


# ============================================================================ sidebar: run a mission
with st.sidebar:
    st.header("Run a mission")
    transport = st.radio("Transport", ["TCP", "UDP"], horizontal=True)
    sources = st.slider("Sources", 1, 3, 3)
    if st.button("Run mission", type="primary", width="stretch"):
        args = ["-m", "experiments.run_mission", "--demo", "--sources", str(sources)]
        if transport == "UDP":
            args += ["--transport", "udp"]
        with st.spinner(f"Running {transport} mission with {sources} source(s)..."):
            code, out = run_cmd(args)
        st.session_state["mission"] = (f"{transport} mission", code, out)
    show_result("mission")

st.title("HEAR-ViT: Split Learning for UAV Swarms")
st.markdown("<div class='app-sub'>HEAR-ViT · Heterogeneity-Aware Energy-Efficient Asynchronous Split Learning for UAV Swarms</div>", unsafe_allow_html=True)
log = load_log()
tab_mission, tab_results = st.tabs(["Mission", "Results"])

# ============================================================================ mission tab
with tab_mission:
    st.header("How it works")
    pipeline = os.path.join(ROOT, "app", "fig_pipeline.png")
    if os.path.isfile(pipeline):
        st.image(pipeline, width="stretch")
    st.markdown(
        "- Each drone runs the first blocks of a ViT-B/16 for its tier (Weak 2 / Medium 4 / Strong 6) "
        "and sends the intermediate features (\"smashed data\"), not the raw image.\n"
        "- PSO picks a multi-hop relay route that balances distance and relay battery.\n"
        "- The Base Station runs the remaining blocks and returns the prediction.")

    if log is None or log.empty:
        st.info(f"No demo mission logged yet ({MISSION_LOG}). Use 'Run mission' in the sidebar.")
    else:
        runs = runs_in_order(log)
        latest = runs[-1]
        rows = log[log["run_id"] == latest]

        # ---------------------------------------------------------------- b. latest mission
        st.header("Latest mission")
        r0 = rows.iloc[0]
        show_run_heading(latest, r0["transport"])
        st.caption(f"{r0['n_drones']} drones  |  source: outputs/demo/mission_log.csv")
        vals = lambda c, s=1.0: [num(v) * s for v in rows[c] if num(v) is not None]
        avg = lambda xs: f"{sum(xs) / len(xs):.2f}" if xs else "n/a"
        c1, c2, c3 = st.columns(3)
        c1.metric("Avg PDR % (MEASURED)", avg(vals("packet_delivery_ratio_MEASURED", 100)))
        c2.metric("Avg delay s (MODELED)", avg(vals("e2e_delay_s_MODELED")))
        c3.metric("Avg energy J (MODELED)", avg(vals("energy_total_J_MODELED")))
        table = pd.DataFrame({
            "Source": rows["source"],
            "Tier": rows["tier"],
            "ViT blocks on drone": rows["vit_blocks"],
            "Route": [r.replace("Base_Station", "BS").replace("Drone_", "D").replace("->", " → ") or "n/a"
                      for r in rows["route"]],
            "PDR %": [f2(v, 100) for v in rows["packet_delivery_ratio_MEASURED"]],
            "Delay s (modeled)": [f2(v) for v in rows["e2e_delay_s_MODELED"]],
            "Energy J (modeled)": [f2(v) for v in rows["energy_total_J_MODELED"]],
            "Top-1 match": [tick(v) for v in rows["top1_matches_full_MEASURED"]],
        })
        show_df(table, {"Source": 110, "Tier": 90, "ViT blocks on drone": 150, "Route": 230, "PDR %": 90,
                        "Delay s (modeled)": 150, "Energy J (modeled)": 160, "Top-1 match": 110})
        errs = rows[rows["error"] != ""]
        for _, e in errs.iterrows():
            st.error(f"{e['source']}: {e['error']}")

        # ---------------------------------------------------------------- c. TCP vs UDP
        st.header("TCP vs UDP")
        by_t = {t: [r for r in runs if (log.loc[log["run_id"] == r, "transport"].iloc[0]).lower() == t]
                for t in ("tcp", "udp")}
        if by_t["tcp"] and by_t["udp"]:
            pair = {t: log[log["run_id"] == by_t[t][-1]] for t in ("tcp", "udp")}
            cols = st.columns(2)
            for col, t in zip(cols, ("tcp", "udp")):
                rid, rr = by_t[t][-1], pair[t]
                with col:
                    show_run_heading(rid, t)
                    show_df(pd.DataFrame({
                        "Per run": ["Avg PDR % (MEASURED)", "Avg delay s (MODELED)", "Avg energy J (MODELED)"],
                        "Value": [mean_of(rr, "packet_delivery_ratio_MEASURED", 100),
                                  mean_of(rr, "e2e_delay_s_MODELED"), mean_of(rr, "energy_total_J_MODELED")],
                    }), {"Per run": 230, "Value": 90})
                    show_df(pd.DataFrame({
                        "Source": rr["source"],
                        "PDR %": [f2(v, 100) for v in rr["packet_delivery_ratio_MEASURED"]],
                        "Top-1 match": [tick(v) for v in rr["top1_matches_full_MEASURED"]],
                    }))
            st.caption(compare_text(pair["tcp"], pair["udp"]))
        else:
            missing = " and ".join(t.upper() for t in ("tcp", "udp") if not by_t[t])
            st.info(f"No {missing} run in outputs/demo yet. Run one from the sidebar to compare.")

        # ---------------------------------------------------------------- d. replay
        st.header("Replay")
        tag = open(REPLAY_TAG, encoding="utf-8").read().strip() if os.path.isfile(REPLAY_TAG) else ""
        if st.button(f"Make replay of {run_label(latest, r0['transport'])}"):
            lock = replay_lock()
            if not lock.acquire(blocking=False):     # one render at a time, across all browser tabs / sessions
                st.warning("A replay is already being rendered (maybe from another browser tab). "
                           "Wait for it to finish, then reload the page.")
            else:
                try:
                    with st.spinner("Rendering replay video (1-2 minutes)..."):
                        code, out = run_cmd(["-m", "experiments.demo_viz", "--run-id", latest,
                                             "--save", os.path.relpath(REPLAY, ROOT)])
                    if code == 0 and os.path.isfile(REPLAY):
                        with open(REPLAY_TAG, "w", encoding="utf-8") as f:
                            f.write(latest)
                        tag = latest
                    elif code == 0:
                        code, out = 1, out + ("\nreplay finished but no .mp4 was written "
                                              "(a GIF fallback may have been used)")
                    st.session_state["replay"] = ("Replay", code, out)
                finally:
                    lock.release()
        show_result("replay")
        if os.path.isfile(REPLAY) and tag == latest:
            codec = mp4_codec(REPLAY)
            if codec == "mp4v":
                st.warning("This replay uses the mp4v codec (OpenCV fallback), which most browsers cannot play, "
                           "so it is not embedded here. Click 'Make replay' again or open it in a video player:")
            else:
                st.video(REPLAY)
                st.caption(f"Replay of run_id {tag} (H.264). If the player stays black, open the file in a video player.")
            st.code(REPLAY, language=None)
            if hasattr(os, "startfile") and st.button("Open in video player"):
                os.startfile(REPLAY)
        elif os.path.isfile(REPLAY):
            st.info(f"The existing replay is from run {tag or 'unknown'}, not the latest run. Click 'Make replay'.")
        else:
            st.info("No replay for the latest run yet. Click 'Make replay'.")

# ============================================================================ results tab
with tab_results:
    st.header("Experiment results (5 seeds, 3-15 drones)")

    def show_fig(name):
        path = os.path.join(FIGS, name)
        if os.path.isfile(path):
            st.image(path, width="stretch")
        else:
            st.warning(f"Figure not found: outputs/figures/{name}")

    for name, title, takeaway in FIGURES:
        st.subheader(title)
        show_fig(name)
        st.caption(takeaway)
    with st.expander("More results: baselines and routing stress", expanded=False):
        for name, title in MORE_FIGURES:
            st.subheader(title)
            show_fig(name)
