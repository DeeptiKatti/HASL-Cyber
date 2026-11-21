# HEAR-ViT (HASL)

**Heterogeneity-Aware Energy-Efficient Asynchronous Split Learning for UAV Swarms using Vision Transformers**
RV University · Guide: Dr. Ishita Chakraborty · Application: disaster management with aerial images (DOTA v1.5)

A swarm of heterogeneous drones (Weak / Medium / Strong) each runs the first part of a Vision Transformer on an
aerial image and sends the intermediate activations ("smashed data") over a multi-hop relay route to a Base
Station, which runs the rest of the model. Images are stitched and JPEG-compressed first. The Base Station
handles drones asynchronously and down-weights stale updates with α = 1 / (1 + τ)^γ.

## Layout

```
configs/default.yaml     single source of truth: paths, ports, tiers, powers, radio params, seeds
hasl/
  config.py              loads the YAML; resolves paths from the project root
  data/                  dataset.py, preprocess.py, dataloader.py  (DOTA v1.5, 1024 split)
  imaging/               stitching.py, compression.py
  models/                vit.py (timm ViT-B/16, loaded once), split_vit.py (ClientViT(cut), ServerViT(cut))
  swarm/                 drone.py, swarm.py, scheduler.py (battery-aware), routing.py, energy.py
  network/               protocol.py (JSON header + raw bytes, packets), channel.py (modeled loss/delay),
                         node.py (one node = own TCP+UDP sockets, store-and-forward), base_station.py
  training/              Phase 4: model_parts, core (server rules, timeline replay), server / drone_worker /
                         relay_host processes, metrics
  viz/                   plots.py    (savefig only)
experiments/            run_compression.py (Phase 1), run_routing.py (Phase 2),
                        run_mission.py (Phase 3: 15 drones, 5 sources, real multi-hop TCP/UDP),
                        run_tier_benchmark.py, run_training.py, phase4_figures.py (Phase 4)
tests/                   pytest smoke tests
notebooks/               01-04 exploration notebooks (import from `hasl`)
legacy/                  old code, for reference only
outputs/  logs/ figures/ tensors/
METRICS.md               every reported column: unit + MEASURED / MODELED
```

## Setup (Windows, Python 3.11)

```
hasl-env\Scripts\activate
python -m pip install -r requirements.txt
python -m pip install -e .          # makes `import hasl` work everywhere (incl. notebooks)
```

The dataset is read from `dataset/DOTA/DOTAv1.5-1024/DOTAv1.5-1024` (set in `configs/default.yaml`) and is never modified.

## Run

```
python -m pytest                    # smoke tests
python -m experiments.run_mission   # one end-to-end mission
```

## Status

| Phase | Content | State |
|---|---|---|
| 0 | Bug fixes, package layout, config, tests | done |
| 1 | JPEG internals (DCT, quantisation, Huffman, bitstream), measured: `python -m experiments.run_compression` | done |
| 2 | Real PSO routing (random-key PSO vs Dijkstra vs exhaustive optimum): `python -m experiments.run_routing` | done |
| 3 | Real multi-hop swarm network (TCP/UDP, real ViT split per tier, energy): `python -m experiments.run_mission --transport tcp\|udp` | done |
| 4 | Async split learning (alpha = 1/(1+tau)^gamma) vs sync on DOTA multi-label: `python -m experiments.run_tier_benchmark`, `python -m experiments.run_training --all` | done |
| 5 | Scaling experiments N = 3, 6, 9, 12, 15 | planned |

Known limitations: all nodes run on one laptop over loopback, so wireless delay, loss and energy are MODELED (see METRICS.md); Phase 4 training is one seed, ~1 epoch per run (see METRICS.md 2d).
