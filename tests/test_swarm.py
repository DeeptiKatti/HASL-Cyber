import pytest

from hasl.swarm.energy import compute_energy_j, radio_rx_energy_j, radio_tx_energy_j
from hasl.swarm.scheduler import BatteryAwareScheduler
from hasl.swarm.swarm import build_swarm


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
