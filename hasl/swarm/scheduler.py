"""
hasl/swarm/scheduler.py

Battery-aware resource scheduler (idea from Shruti's evaluator,
legacy/shruti_evaluator/scheduler.py).

Rule: each tier normally runs its own number of ViT blocks on the drone
(Weak 2, Medium 4, Strong 6). If the drone's battery is below
`low_battery_pct` (20 %), it drops ONE tier step, i.e. it runs the next
lower tier's block count and offloads more blocks to the Base Station.
Weak is already the lowest tier, so it stays at 2
(same as Shruti's `max(1, base_layers - 1)`).

Only the rule is reused. Shruti's timings, sleeps, random delays and
sync/async multipliers are NOT reused.
"""

from hasl.config import load_config


class BatteryAwareScheduler:
    def __init__(self, cfg=None):
        cfg = cfg or load_config()
        self.tiers = cfg["tiers"]
        self.order = cfg["scheduler"]["tier_order"]
        self.threshold = cfg["scheduler"]["low_battery_pct"]

    def blocks_for(self, tier, battery_pct):
        """Number of ViT blocks the drone should run locally (= the cut point)."""
        if tier not in self.tiers:
            raise ValueError(f"Unknown tier: {tier}")
        if battery_pct < self.threshold:
            step = max(0, self.order.index(tier) - 1)
            return self.tiers[self.order[step]]["vit_blocks"]
        return self.tiers[tier]["vit_blocks"]
