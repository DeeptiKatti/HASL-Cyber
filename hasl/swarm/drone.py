"""
hasl/swarm/drone.py

A single drone's state. The battery is tracked in Joules (MODELED); % is
derived from it. Each drone owns its own battery, so energy spent is never
lost (the old backend changed a copy in the server process only).
"""

from dataclasses import dataclass, field


@dataclass
class Drone:
    name: str
    tier: str                    # "Weak" | "Medium" | "Strong"
    pos: tuple                   # (x, y) metres
    capacity_j: float            # MODELED: from battery_mah and battery_v
    start_battery_pct: float     # assumed parameter (MODELED)
    energy_used_j: float = 0.0   # MODELED: running total
    energy_log: list = field(default_factory=list)   # [(kind, joules)]

    @property
    def start_energy_j(self):
        return self.capacity_j * self.start_battery_pct / 100.0

    @property
    def remaining_j(self):
        return max(0.0, self.start_energy_j - self.energy_used_j)

    @property
    def battery_pct(self):
        return 100.0 * self.remaining_j / self.capacity_j

    def consume(self, joules, kind="other"):
        """Spend `joules` (MODELED) from this drone's battery."""
        if joules < 0:
            raise ValueError("energy must be >= 0")
        self.energy_used_j += joules
        self.energy_log.append((kind, joules))
        return self.battery_pct
