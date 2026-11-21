"""
hasl/swarm/state.py

ONE shared, thread-safe record of every drone's battery (MODELED energy accounting).

* Built from build_swarm() (assumed start battery %, capacity from mAh and V), or loaded from
  outputs/logs/swarm_state.json to continue a previous mission (mission.resume_state: true).
* Every node thread spends energy through consume(); a lock makes concurrent updates safe
  (a relay can be forwarding for two sources at the same time).
* save() writes the whole state to JSON so batteries persist between missions.
"""

import json
import os
import threading

from hasl.config import battery_capacity_j, load_config
from hasl.swarm.drone import Drone
from hasl.swarm.swarm import build_swarm


class SwarmState:
    def __init__(self, drones):
        self.drones = drones                      # {name: Drone}
        self.lock = threading.Lock()
        self.breakdown = {n: {"compute": 0.0, "tx": 0.0, "rx": 0.0} for n in drones}

    # ---------------------------------------------------------------- construction
    @classmethod
    def fresh(cls, n_drones, cfg=None):
        cfg = cfg or load_config()
        return cls(build_swarm(n_drones, cfg))

    @classmethod
    def load(cls, path, cfg=None):
        cfg = cfg or load_config()
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        drones = {}
        for name, d in data["drones"].items():
            drones[name] = Drone(name=name, tier=d["tier"], pos=tuple(d["pos"]),
                                 capacity_j=battery_capacity_j(cfg["tiers"][d["tier"]]),
                                 start_battery_pct=d["start_battery_pct"], energy_used_j=d["energy_used_j"])
        st = cls(drones)
        for name, d in data["drones"].items():
            st.breakdown[name] = dict(d["energy_breakdown_j"])
        return st

    def save(self, path):
        with self.lock:
            data = {"drones": {n: {
                "tier": d.tier, "pos": list(d.pos), "capacity_j": d.capacity_j,
                "start_battery_pct": d.start_battery_pct, "energy_used_j": d.energy_used_j,
                "battery_pct": d.battery_pct, "energy_breakdown_j": self.breakdown[n],
            } for n, d in self.drones.items()}}
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1)
        os.replace(tmp, path)

    # ---------------------------------------------------------------- use
    def consume(self, name, joules, kind):
        """Spend `joules` (MODELED) from drone `name`. kind in compute|tx|rx. Returns (pct_before, pct_after)."""
        if kind not in ("compute", "tx", "rx"):
            raise ValueError(kind)
        with self.lock:
            d = self.drones[name]
            before = d.battery_pct
            d.consume(joules, kind)
            self.breakdown[name][kind] += joules
            return before, d.battery_pct

    def battery_pct(self, name):
        with self.lock:
            return self.drones[name].battery_pct

    def snapshot_pct(self):
        with self.lock:
            return {n: d.battery_pct for n, d in self.drones.items()}

    def positions(self):
        return {n: d.pos for n, d in self.drones.items()}

    def tiers(self):
        return {n: d.tier for n, d in self.drones.items()}
