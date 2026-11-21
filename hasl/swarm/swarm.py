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


def _draw(num_drones, cfg, rng):
    sw = cfg["swarm"]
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


def build_swarm(num_drones=None, cfg=None, seed=None):
    """Return {name: Drone} for Drone_1 .. Drone_N (one draw, no connectivity check)."""
    cfg = cfg or load_config()
    num_drones = num_drones or cfg["swarm"]["num_drones"]
    rng = random.Random(cfg["seeds"]["python"] if seed is None else seed)
    return _draw(num_drones, cfg, rng)


def all_connected(swarm, cfg):
    """True if EVERY drone has a multi-hop path to the Base Station within comm_range_m."""
    from hasl.swarm.routing import build_graph, reachable
    _, _, adj = build_graph({n: d.pos for n, d in swarm.items()}, cfg["swarm"]["base_station_pos"],
                            cfg["radio"]["comm_range_m"])
    return all(reachable(n, adj) for n in swarm)


def place_connected(num_drones, cfg=None, seed=None):
    """Phase 5 placement (swarm.placement): same area and range for every N; positions (and start
    batteries) drawn from ONE seeded random stream and RE-DRAWN until every drone reaches the Base
    Station. Returns (swarm, n_redraws). n_redraws = 0 means the first draw was already connected
    (that first draw is identical to build_swarm with the same seed)."""
    cfg = cfg or load_config()
    rng = random.Random(cfg["seeds"]["python"] if seed is None else seed)
    pl = cfg["swarm"]["placement"]
    for k in range(pl["max_redraws"] + 1):
        swarm = _draw(num_drones, cfg, rng)
        if not pl["redraw_until_connected"] or all_connected(swarm, cfg):
            return swarm, k
    raise RuntimeError(f"no connected placement for {num_drones} drones in {pl['max_redraws']} re-draws")
