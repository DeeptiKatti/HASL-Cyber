import os
import random

import matplotlib.pyplot as plt
import pytest

from hasl.swarm.energy import compute_energy_j, radio_rx_energy_j, radio_tx_energy_j
from hasl.swarm.routing import find_optimal_route
from hasl.swarm.scheduler import BatteryAwareScheduler
from hasl.swarm.swarm import build_swarm
from hasl.viz.plots import plot_pso_network


# ---------- swarm / drone
def test_swarm_tiers_and_reproducible(cfg):
    s1, s2 = build_swarm(15, cfg), build_swarm(15, cfg)
    assert [d.tier for d in s1.values()][:6] == ["Weak", "Medium", "Strong"] * 2
    assert [d.pos for d in s1.values()] == [d.pos for d in s2.values()]
    assert len(build_swarm(3, cfg)) == 3


def test_drone_battery_accounting(cfg):
    d = build_swarm(1, cfg)["Drone_1"]          # Weak, 39 960 J capacity
    start = d.battery_pct
    d.consume(399.6, "test")                    # 1 % of capacity
    assert d.battery_pct == pytest.approx(start - 1.0)
    with pytest.raises(ValueError):
        d.consume(-1)


# ---------- scheduler (Shruti's battery rule)
@pytest.mark.parametrize("tier,battery,blocks", [
    ("Weak", 80, 2), ("Medium", 80, 4), ("Strong", 80, 6),
    ("Weak", 10, 2), ("Medium", 10, 2), ("Strong", 10, 4),
    ("Strong", 20.0, 6),      # threshold is strictly "< 20"
    ("Strong", 19.99, 4),
])
def test_battery_aware_scheduler(cfg, tier, battery, blocks):
    assert BatteryAwareScheduler(cfg).blocks_for(tier, battery) == blocks


# ---------- energy (MODELED equations)
def test_energy_equations(cfg):
    r = cfg["radio"]
    assert compute_energy_j(2.0, 0.5) == pytest.approx(1.0)
    # 1000 bits over 100 m: 50e-9*1000 + 100e-12*1000*100^2 = 5e-5 + 1e-3
    assert radio_tx_energy_j(1000, 100, r) == pytest.approx(1.05e-3)
    assert radio_rx_energy_j(1000, r) == pytest.approx(5e-5)


# ---------- routing (old algorithm, SyntaxError fixed)
def test_route_from_given_source(cfg, tmp_path):
    swarm = build_swarm(15, cfg)
    pos = {n: d.pos for n, d in swarm.items()}
    bat = {n: d.start_battery_pct for n, d in swarm.items()}
    fig = tmp_path / "route.png"
    r1 = find_optimal_route("Drone_7", pos, bat, (250, 250), rng=random.Random(1), figure_path=str(fig), verbose=False)
    r2 = find_optimal_route("Drone_7", pos, bat, (250, 250), rng=random.Random(1), verbose=False)
    assert r1[0] == "Drone_7" and r1[-1] == "Base_Station" and len(r1) == 4
    assert len(set(r1)) == 4
    assert r1 == r2
    assert os.path.getsize(fig) > 0


def test_plot_never_calls_show(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("plt.show() must not be called")
    monkeypatch.setattr(plt, "show", boom)
    out = plot_pso_network({"A": (0, 0), "B": (10, 10)}, ["A", "B", "Base_Station"], (5, 5), str(tmp_path / "p.png"))
    assert os.path.getsize(out) > 0
