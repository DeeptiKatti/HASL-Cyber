"""
hasl/swarm/swarm.py

Builds a heterogeneous swarm of N drones (taken out of the old backend's
DRONES_SWARM loop). Tiers cycle Weak, Medium, Strong (Drone_1 = Weak,
Drone_2 = Medium, Drone_3 = Strong, ...), as before.

Positions and starting battery % are random but seeded -> reproducible.
"""

import random

from hasl.config import battery_capacity_j, load_config
from hasl.swarm.drone import Drone


def build_swarm(num_drones=None, cfg=None, seed=None):
    """Return {name: Drone} for Drone_1 .. Drone_N."""
    cfg = cfg or load_config()
    sw = cfg["swarm"]
    num_drones = num_drones or sw["num_drones"]
    rng = random.Random(cfg["seeds"]["python"] if seed is None else seed)
    lo, hi = sw["initial_battery_pct"]
    ax, ay = sw["area_m"]
    pattern = sw["tier_pattern"]

    swarm = {}
    for i in range(1, num_drones + 1):
        tier = pattern[(i - 1) % len(pattern)]
        battery = rng.randint(lo, hi)
        pos = (rng.randint(0, ax), rng.randint(0, ay))
        swarm[f"Drone_{i}"] = Drone(
            name=f"Drone_{i}",
            tier=tier,
            pos=pos,
            capacity_j=battery_capacity_j(cfg["tiers"][tier]),
            start_battery_pct=float(battery),
        )
    return swarm
