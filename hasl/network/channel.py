"""
hasl/network/channel.py

MODELED wireless link. Everything here is an equation with assumed parameters
(configs/default.yaml -> channel, radio). Nothing is measured.

Packet loss per hop:   p(d) = p0 + (p_edge - p0) * (d / R)^2        (R = comm range)
  The RECEIVER decides whether each arriving data packet is lost, so the packet was really sent
  over the socket (and its energy spent) and is then discarded. The decision is a deterministic
  function of (seed, message id, hop index, round, packet sequence number), so a run can be
  repeated exactly and does not depend on thread timing.

Air delay per hop:     t = bits / bitrate + d / c                    (transmission + propagation)
"""

import numpy as np

SPEED_OF_LIGHT = 3.0e8


def loss_probability(distance_m, cfg):
    ch, R = cfg["channel"], cfg["radio"]["comm_range_m"]
    x = min(max(distance_m / R, 0.0), 1.0)
    return ch["loss_p0"] + (ch["loss_p_edge"] - ch["loss_p0"]) * x * x


class LossChannel:
    def __init__(self, cfg):
        self.cfg = cfg
        self.seed = int(cfg["channel"]["seed"])

    def dropped(self, msg_id, hop_index, round_no, seq, total, distance_m):
        """True if packet `seq` of message `msg_id` is lost on hop `hop_index` in round `round_no`."""
        rng = np.random.default_rng([self.seed, int(msg_id), int(hop_index), int(round_no)])
        u = rng.random(int(total))            # one uniform number per sequence number
        return bool(u[seq] < loss_probability(distance_m, self.cfg))

    def drop_mask(self, msg_id, hop_index, round_no, total, distance_m):
        rng = np.random.default_rng([self.seed, int(msg_id), int(hop_index), int(round_no)])
        return rng.random(int(total)) < loss_probability(distance_m, self.cfg)


def air_delay_s(bits, distance_m, bitrate_bps):
    """MODELED: transmission time + propagation time for one hop."""
    return bits / bitrate_bps + distance_m / SPEED_OF_LIGHT
