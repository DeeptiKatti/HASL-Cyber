# legacy/: reference only, not used by any code

| File | What it was | Replaced by |
|---|---|---|
| `cyber_comm_backend.py` | July 15-drone socket backend (toy 512-dim model) | `hasl/network/` (Phase 3) |
| `backend_phase0.py` | Phase 0 cleaned-up backend (toy model, one direct TCP link, pickle) | `hasl/network/node.py`, `base_station.py` (Phase 3) |
| `run_mission_phase0.py` | Phase 0 mission (stitch, compress, 1 drone) | `experiments/run_mission.py` (Phase 3) |
| `routing_random_candidates.py` | Phase 0 routing: 5 random 2-relay candidates | `hasl/swarm/routing.py` (real PSO, Phase 2) |
| `main_pipeline.py` | July pipeline; stopped after compression and would hang on `server_process.wait()` | `experiments/run_mission.py` |
| `test_dataset.py` | Loaded `outputs/compressed_map.jpg` through the dataset class | `tests/` |
| `README_old.md` | Week-1 README | `README.md` |
| `shruti_evaluator/` | Shruti's evaluator. **Its results are not real**; see `shruti_evaluator/NOT_REAL_RESULTS.md` | tier powers → `configs/default.yaml`; battery rule → `hasl/swarm/scheduler.py` |

These files use the old `sys.path` imports and will not run from this folder. Do not import them.
