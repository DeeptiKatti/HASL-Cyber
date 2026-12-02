# HEAR-ViT (HASL)

**Heterogeneity-Aware Energy-Efficient Asynchronous Split Learning for UAV Swarms using Vision Transformers**
RV University · Guide: Dr. Ishita Chakraborty · Application: disaster management with aerial images (DOTA v1.5)

A swarm of heterogeneous drones (Weak / Medium / Strong) each runs the first part of a Vision Transformer
(ViT-B/16) on an aerial image and sends the intermediate activations ("smashed data") over a PSO-chosen multi-hop
relay route to a Base Station, which runs the rest of the model. Images are stitched and JPEG-compressed. In
training, the Base Station handles drones asynchronously and down-weights stale updates with α = 1 / (1 + τ)^γ.

## What is MEASURED and what is MODELED

Every CSV column ends in `_MEASURED` or `_MODELED`; `METRICS.md` explains each column (unit, meaning, label).

* **MEASURED** (the code really did it on this laptop): JPEG encoding stage by stage, PSO / Dijkstra search,
  ViT compute times, every packet sent / received / dropped / retransmitted, bytes, loopback transfer times,
  τ (staleness), losses and accuracy, wall-clock times.
* **MODELED** (computed from assumed parameters in `configs/default.yaml`): packet loss per hop (seeded,
  distance-dependent; the drop decisions then really happen), air delay at 6 Mbit/s, radio + compute energy (J),
  battery %, route fitness F, the MODELED timelines.
* **Emulated hardware:** drone tiers differ by the number of ViT blocks they run (2 / 4 / 6) and by torch thread
  count (1 / 2 / 4) on one 8-core laptop.

## Layout

```
configs/default.yaml     single source of truth: paths, ports, tiers, powers, radio, seeds, experiment budgets
hasl/
  config.py              loads the YAML; resolves paths from the project root
  data/                  DOTA v1.5 loading, preprocessing, multi-label subsets (Phase 4)
  imaging/               stitching, own numpy baseline JPEG encoder (jpeg_codec.py, jpeg_tables.py)
  models/                vit.py (timm ViT-B/16, loaded once), split_vit.py (ClientViT(cut), ServerViT(cut))
  swarm/                 drone, swarm (placement, re-draw until connected), scheduler (battery-aware),
                         routing (random-key PSO, Dijkstra, exhaustive), energy (first-order radio model), state
  network/               protocol (JSON header + raw bytes, 1,500-B packets), channel (modeled loss / delay),
                         node (own TCP + UDP sockets, store-and-forward), base_station (own process, real ViT)
  training/              Phase 4: model parts, server rules + timeline replay, server / drone / relay processes
  viz/plots.py           all figures (savefig only)
experiments/             one script per phase (commands below)
tests/                   pytest (101 tests incl. real network / ViT / mini-mission tests)
notebooks/               exploration notebooks (import from `hasl`)
legacy/                  old code, for reference only (not used by any result)
outputs/logs/            every CSV result          outputs/figures/   every figure
outputs/RESULTS_FOR_REPORT.md   every report placeholder -> value + source CSV / column
METRICS.md               every column: unit + MEASURED / MODELED, assumed parameters
```

## Setup (Windows, Python 3.11)

```
python -m venv hasl-env
hasl-env\Scripts\activate
python -m pip install -r requirements.txt
python -m pip install -e .          # makes `import hasl` work everywhere (incl. notebooks)
python -m pytest -q                 # all tests (~1 min)
```

The dataset is read from `dataset/DOTA/DOTAv1.5-1024/DOTAv1.5-1024` (`paths.dataset_root` in the config) and is
never modified. The pretrained ViT-B/16 weights are downloaded once by timm. Networking uses `127.0.0.1`,
ports 29500 + drone number (Base Station 29500).

## Experiments (exact commands, in phase order)

| Phase | Command | Time on this laptop | Main outputs |
|---|---|---|---|
| 1 JPEG internals | `python -m experiments.run_compression` | ~1 min | `compression_results.csv`, JPEG figures |
| 2 PSO routing | `python -m experiments.run_routing` | ~1 min | `routing_results.csv`, `routing_route_*.png`, `routing_pso_convergence.png` |
| 3 one mission (15 drones, 5 sources) | `python -m experiments.run_mission --transport tcp` (or `udp`; `--dtype float16\|int8`) | ~30 s | `mission_log.csv`, `hop_log.csv`, `swarm_state.json` |
| 4 tier benchmark | `python -m experiments.run_tier_benchmark` | ~5 min | `tier_benchmark.csv` |
| 4 training (pilot -> sync, async γ=0, γ=1) | `python -m experiments.run_training --all` | ~1.5 h | `training_*.csv`, `sync_rounds.csv`, `eval_results.csv`, `phase4_*.png` |
| 4 sync-240 fair control | `python -m experiments.run_training --mode sync --sync-per-drone-steps` | ~30 min | same files, run tag `sync240` |
| 4 reference rows | `python -m experiments.run_training --reference` | ~2 min | `eval_results.csv` (untrained, chance) |
| 4 straggler | `python -m experiments.run_training --mode async --gamma 0 --straggler` (and `--gamma 1`), then `--sync-straggler-replay` | ~25 min each | `straggler_summary.csv`, `phase4_straggler_*.png` |
| 4 figures | `python -m experiments.phase4_figures` | seconds | `phase4_*.png` |
| 5 everything | `python -m experiments.run_phase5 --all` (pilot -> seed gate -> scaling, baselines, stress -> analysis; missions already in the log are skipped, so a crashed run can be resumed) | ~40 min | `phase5_*.csv`, `routing_stress*.csv`, `fig_*.png`, `RESULTS_FOR_REPORT.md` |
| 5 parts | `python -m experiments.run_phase5 --scaling --seeds 42 43 44` / `--baselines` / `--stress` | | |
| 5 analysis only | `python -m experiments.phase5_analysis` | seconds | summaries, figures, `RESULTS_FOR_REPORT.md` |

Results CSVs are appended (each run has its own `run_id`); the analysis scripts use the latest runs.

## Demo

A demo mission writes `mission_log.csv`, `hop_log.csv` and `swarm_state.json` to `outputs/demo/` (git-ignored),
never to `outputs/logs/`, so no reported number changes. It ends with a per-source summary table.

```
python -m experiments.run_mission --demo --sources 3                 # one live mission (~30 s)
python -m experiments.demo_viz                                      # animated replay of the latest demo run
python -m experiments.demo_viz --save outputs/demo/mission_replay.mp4    # save it (OpenCV / .gif if no ffmpeg)
```

Replay a run that is already in the result logs (read-only; nothing in `outputs/logs/` is written):

```
python -m experiments.demo_viz --logs-dir outputs/logs --run-id <run_id>     # e.g. 20261121_175803_udp
```

Other options: `--speed 2` (faster playback), `--frame outputs/demo/frame.png` (save one still frame).
The replay only shows values from the logs; anything not logged is shown as `n/a`. Drone positions come from
`swarm_state.json` and are checked against the logged hop distances. Batteries of idle drones are shown only if
that file belongs to the replayed run. The 224×224 inset needs the DOTA val images on disk.

## UI

A small local Streamlit page for live demos (works offline; `pip install streamlit`, tested with 1.67.0):

```
hasl-env\Scripts\streamlit run app/demo_app.py
```

Sidebar: pick TCP / UDP and 1-3 sources, then **Run mission** (runs `experiments.run_mission --demo` with
`HF_HUB_OFFLINE=1`; console output in a collapsible box). The **Mission** tab shows the latest run in
`outputs/demo/mission_log.csv` (averages + per-source table), the latest TCP and UDP runs side by side, and
**Make replay** (`experiments.demo_viz --save outputs/demo/mission_replay_ui.mp4`). OpenCV writes mp4v, which
browsers usually cannot play, so the page then gives the file path and an *Open in video player* button.
The **Results** tab shows existing figures from `outputs/figures/`. The page only displays logged values.

## Status

| Phase | Content | State |
|---|---|---|
| 0 | Bug fixes, package layout, config, tests | done |
| 1 | JPEG internals (colour transform, DCT, quantisation, zigzag, RLE, Huffman, bitstream), verified against OpenCV | done |
| 2 | Random-key PSO routing vs Dijkstra vs exhaustive optimum | done |
| 3 | Real multi-hop swarm network (TCP / UDP, real ViT split per tier, modeled loss / delay / energy) | done |
| 4 | Async vs sync split learning on DOTA multi-label, staleness weighting, fair control, straggler | done |
| 5 | Scaling N = 3..15, baselines (direct, raw, JPEG, float16, int8), routing stress 50 / 100 drones | done |

## Limitations

* One laptop: all drones, relays and the Base Station run as processes / threads on one CPU over loopback. Wireless
  loss, air delay, energy and battery are MODELED; there is no channel contention between drones and **no flight
  energy** (so battery drops per mission are tiny; joules are the main energy metric).
* Drone hardware is emulated (blocks on the drone + torch thread count); compute times are laptop times.
* Smashed float32 data (605,184 B per image) is **larger** than the raw 224×224 image (150,528 B); the benefit of
  split computing here is keeping raw images on the drone and moving compute to the Base Station, not less traffic.
* Direct-to-BS baseline: links beyond 200 m are kept alive with loss capped at 10 % (favours the baseline).
* Phase 4: one seed and about one epoch per run; differences below ~0.01–0.02 mAP are within noise. The task is
  16-class multi-label classification, not DOTA detection.
* Phase 5: 5 seeds per configuration; scaling only up to 15 drones over the real network (routing alone to 100).
