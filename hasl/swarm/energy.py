"""
hasl/swarm/energy.py

Energy equations. Everything returned here is MODELED (computed from an
equation and assumed parameters in configs/default.yaml). An input such as
compute time may itself be MEASURED; the resulting Joules are still MODELED.

Only computation and communication energy are modeled — NOT flight /
propulsion energy — so battery % changes per transmission are small.
Joules are the main energy metric.
"""


def compute_energy_j(cpu_power_w, compute_time_s):
    """MODELED: E = P_cpu * t   (t is typically a MEASURED compute time)."""
    return cpu_power_w * compute_time_s


def radio_tx_energy_j(bits, distance_m, radio_cfg):
    """MODELED, first-order radio model (Heinzelman et al., 2000):
    E_tx = E_elec * k + eps_amp * k * d^2"""
    return radio_cfg["e_elec_j_per_bit"] * bits + radio_cfg["eps_amp_j_per_bit_m2"] * bits * distance_m ** 2


def radio_rx_energy_j(bits, radio_cfg):
    """MODELED, first-order radio model: E_rx = E_elec * k"""
    return radio_cfg["e_elec_j_per_bit"] * bits
