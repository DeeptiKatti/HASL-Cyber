# legacy/: reference only, not used by any code

| File | What it was | Replaced by |
|---|---|---|
| `cyber_comm_backend.py` | July 15-drone socket backend (toy 512-dim model) | `hasl/network/backend.py` (Phase 0), rebuilt in Phase 3 |
| `main_pipeline.py` | July pipeline; stopped after compression and would hang on `server_process.wait()` | `experiments/run_mission.py` |
| `test_dataset.py` | Loaded `outputs/compressed_map.jpg` through the dataset class | `tests/` |
| `README_old.md` | Week-1 README | `README.md` |
| `shruti_evaluator/` | Shruti's evaluator. **Its results are not real**; see `shruti_evaluator/NOT_REAL_RESULTS.md` | tier powers → `configs/default.yaml`; battery rule → `hasl/swarm/scheduler.py` |

These files use the old `sys.path` imports and will not run from this folder. Do not import them.
