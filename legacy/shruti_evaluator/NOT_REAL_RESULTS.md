# Not real results: do not cite

This folder is Shruti's July 2026 evaluator, kept **for reference only**.
Its numbers (`outputs/simulation_logs.csv`, `latency_comparison.png`, `energy_comparison.png`,
`battery_levels.png`) are **not measurements** and must not be reused in the report:

| Where | What it does | Why it is not real |
|---|---|---|
| `drone.py` | "compute" = a **freshly created random `nn.Linear`** + `time.sleep(base_compute × layers)` | Not the ViT; the sleep sets the time |
| `drone.py` | "network time" = `time.sleep(random.uniform(...))` per tier | Random delay chosen by the code |
| `drone.py` | battery drain = `energy / 15` | Arbitrary constant |
| `simulator.py`, `graphs.py` | sync time = `max × 1.2`, async time = `mean × 0.85` | Fixed multipliers decide the result |
| `graphs.py` | sync energy = `sum × 1.15`, async energy = `sum × 0.90` | Fixed multipliers decide the result |

**What was folded into the project:**
* `cpu_power` and `tx_power` per tier → `configs/default.yaml` (labelled *assumed parameter (MODELED)*)
* battery-aware rule (battery < 20 % → one tier step fewer ViT blocks on the drone) → `hasl/swarm/scheduler.py`

Its `dataset.py`, `dataloader.py`, `preprocess.py` duplicate the project's and are replaced by `hasl/data/`.
