"""
hasl/training/relay_host.py   - forwarding-only process for every non-training drone (Phase 4)

One Phase 3 Node per drone (own sockets, store-and-forward, emulated TCP recovery), no torch.
Each of these drones' batteries is owned by this process. Runs until "STOP" arrives on stdin,
then dumps all node records and battery states to JSON.

    python -m hasl.training.relay_host <spec.json>
"""

import sys

from hasl.config import load_config
from hasl.network.node import known_nodes
from hasl.network.node import Node
from hasl.swarm.state import SwarmState
from hasl.training.procs import dump, load_spec, ready_and_wait


def main(spec_path):
    spec = load_spec(spec_path)
    cfg = load_config()
    state = SwarmState.fresh(spec["n_drones"], cfg)
    nodes = {n: Node(n, cfg, known_nodes(spec["n_drones"]), energy=state.consume,
                     log=lambda s: print(s, flush=True)).start() for n in spec["relay_names"]}
    print(f"relay host ready: {len(nodes)} nodes", flush=True)
    ready_and_wait("STOP")
    for n in nodes.values():
        n.stop()
    dump(f"{spec['out_dir']}/relays.json", {
        "records": {n: node.export_records() for n, node in nodes.items()},
        "state": {n: {"energy_used_j": state.drones[n].energy_used_j, "breakdown": state.breakdown[n],
                      "battery_pct": state.drones[n].battery_pct, "start_battery_pct": state.drones[n].start_battery_pct}
                  for n in nodes}})
    print("relay host finished", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
