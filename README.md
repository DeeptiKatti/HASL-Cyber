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
  network/               backend.py  (Phase 0: toy model, rebuilt in Phase 3)
  viz/                   plots.py    (savefig only)
experiments/run_mission.py   stitch -> compress -> Base Station + 1 drone over TCP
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
| 3 | Real multi-hop swarm network (TCP/UDP, real ViT split per tier, energy) | planned |
| 4 | Async split learning with staleness-weighted updates vs sync | planned |
| 5 | Scaling experiments N = 3, 6, 9, 12, 15 | planned |

Known Phase 0 limitations: the network backend still uses the July toy model (its prediction is meaningless),
relays don't forward yet.
