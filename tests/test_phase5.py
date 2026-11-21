"""Phase 5 tests: connected placement with re-draws, payload kinds (int8 / raw / JPEG), direct-route
baseline physics, per-mission statistics, and one real end-to-end mini mission."""

import math
import random

import numpy as np
import pytest
import torch

from hasl.network import protocol as P
from hasl.network.base_station import decode_payload
from hasl.network.channel import loss_probability
from hasl.swarm.energy import radio_tx_energy_j
from hasl.swarm.swarm import all_connected, build_swarm, place_connected


# =============================================================================== placement
def test_place_connected_is_deterministic_connected_and_counts_redraws(cfg):
    for n in (3, 6, 15):
        a, ka = place_connected(n, cfg, 43)
        b, kb = place_connected(n, cfg, 43)
        assert ka == kb and [d.pos for d in a.values()] == [d.pos for d in b.values()]
        assert all_connected(a, cfg) and len(a) == n and ka >= 0


def test_first_connected_draw_equals_build_swarm(cfg):
    sw, k = place_connected(15, cfg, 42)
    assert k == 0                                                   # the Phase 2-4 layout was already connected
    assert {n: d.pos for n, d in sw.items()} == {n: d.pos for n, d in build_swarm(15, cfg, 42).items()}


def test_redraw_happens_when_first_draw_is_disconnected(cfg):
    seed = next(s for s in range(200) if not all_connected(build_swarm(3, cfg, s), cfg))
    sw, k = place_connected(3, cfg, seed)
    assert k >= 1 and all_connected(sw, cfg)


# =============================================================================== payload kinds
def test_int8_quantisation_error_bound_and_decode():
    from experiments.run_mission import quantize_int8
    x = np.random.default_rng(0).standard_normal((1, 197, 768)).astype(np.float32) * 3
    q, s = quantize_int8(x)
    assert q.dtype == np.int8 and np.abs(q.astype(np.float32) * s - x).max() <= s / 2 + 1e-6
    data, dt, shape = P.tensor_to_bytes(q)
    assert len(data) == x.size and dt == "int8"
    h = {"payload_kind": "smashed", "dtype": dt, "shape": shape, "cut": 4, "q_scale": s}
    xt, cut = decode_payload(h, data)
    assert cut == 4 and torch.allclose(xt, torch.from_numpy(q.astype(np.float32) * s))


def test_raw_and_jpeg_payloads_reproduce_the_model_input(cfg):
    import cv2
    from experiments.run_mission import image_uint8_224, pick_images
    from hasl.data.preprocess import load_and_preprocess
    path = pick_images(cfg, 1)[0]
    rgb = image_uint8_224(path)
    ref = load_and_preprocess(path).unsqueeze(0)
    data, dt, shape = P.tensor_to_bytes(rgb)
    x, cut = decode_payload({"payload_kind": "image_raw", "dtype": dt, "shape": shape}, data)
    assert cut == 0 and len(data) == 224 * 224 * 3 and torch.allclose(x, ref, atol=1e-5)
    ok, enc = cv2.imencode(".jpg", np.ascontiguousarray(rgb[:, :, ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 50])
    data, dt, shape = P.tensor_to_bytes(enc.reshape(-1).astype(np.uint8))
    xj, cut = decode_payload({"payload_kind": "image_jpeg", "dtype": dt, "shape": shape}, data)
    assert cut == 0 and xj.shape == ref.shape and len(data) < 224 * 224 * 3 / 5
    assert float((xj - ref).abs().mean()) < 0.2                      # lossy but close
    with pytest.raises(P.ProtocolError):
        decode_payload({"payload_kind": "pickle", "dtype": dt, "shape": shape}, data)


# =============================================================================== direct-route baseline physics
def test_direct_link_loss_is_capped_and_energy_uses_full_d2(cfg):
    R = cfg["radio"]["comm_range_m"]
    assert loss_probability(1.5 * R, cfg) == pytest.approx(cfg["channel"]["loss_p_edge"])   # capped (favours direct)
    bits, d = 1e6, 300.0
    assert radio_tx_energy_j(bits, d, cfg["radio"]) == pytest.approx(50e-9 * bits + 100e-12 * bits * d * d)


# =============================================================================== statistics
def test_run_metrics_and_mean_std_hand_example():
    from experiments.phase5_analysis import mean_std, run_metrics
    base = {"error": "", "payload_bytes_MEASURED": 2048, "n_packets": 10, "packets_sent_source_MEASURED": 10,
            "retransmissions_MEASURED": 0, "e2e_delay_s_MODELED": 2.0, "cpu_wait_s_MEASURED": 0,
            "client_compute_s_MEASURED": 0.1, "server_compute_s_MEASURED": 0.1, "air_delay_s_MODELED": 1.8,
            "throughput_loopback_bps_MEASURED": 8 * 1024, "throughput_air_bps_MODELED": 16 * 1024,
            "loopback_transfer_s_MEASURED": 2.0,
            "tensor_sha256_ok_MEASURED": "True", "top1_matches_full_MEASURED": "True",
            "logits_max_abs_diff_vs_full_MEASURED": 0}
    m = [dict(base, packets_received_bs_MEASURED=10, packet_delivery_ratio_MEASURED=1.0, num_relays_MEASURED=1,
              e2e_wallclock_s_MEASURED=1.0),
         dict(base, packets_received_bs_MEASURED=8, packet_delivery_ratio_MEASURED=0.8, num_relays_MEASURED=3,
              e2e_wallclock_s_MEASURED=3.0, tensor_sha256_ok_MEASURED="False")]
    n = [{"role": "source only", "energy_total_J_MODELED": 1.0, "battery_drop_pct_MODELED": 0.1,
          "battery_end_pct_MODELED": 90.0, "bytes_tx_MEASURED": 1024},
         {"role": "source+relay", "energy_total_J_MODELED": 3.0, "battery_drop_pct_MODELED": 0.3,
          "battery_end_pct_MODELED": 70.0, "bytes_tx_MEASURED": 3072}]
    r = run_metrics(m, n)
    assert r["pdr"] == pytest.approx(0.9) and r["relays_per_route"] == 2 and (r["relays_min"], r["relays_max"]) == (1, 3)
    assert r["delay_measured_s"] == 2.0 and r["throughput_measured_KBps"] == 1.0 and r["throughput_modeled_KBps"] == 2.0
    assert r["incomplete_tensors"] == 1 and r["payload_KB"] == 2.0
    assert (r["energy_per_drone_J"], r["energy_source_only_J"], r["energy_relay_J"]) == (2.0, 1.0, 3.0)
    assert r["min_battery_end_pct"] == 70.0 and r["data_tx_per_drone_KB"] == 2.0
    assert mean_std([1, 2, 3]) == (2, 1.0) and mean_std([5]) == (5, 0.0)
    # a transfer below the ~1 ms clock step reads 0 s (blank row throughput): the mission throughput still works
    m[1].update(loopback_transfer_s_MEASURED=0.0, throughput_loopback_bps_MEASURED=8 * 1024)
    assert run_metrics(m, n)["throughput_measured_KBps"] == pytest.approx(4096 / 2.0 / 1024)


# =============================================================================== real mini mission
def test_real_direct_raw_mission_matches_full_model(cfg):
    """3 drones, DIRECT route (one hop each), RAW 224x224 image payload, real Base Station process."""
    from experiments.run_mission import execute_mission, pick_images
    from hasl.swarm.state import SwarmState
    cfg["network"]["base_port"] = random.randint(41000, 59000)
    sw, _ = place_connected(3, cfg, 42)
    state = SwarmState(sw)
    srcs = sorted(sw)
    res = execute_mission(cfg, state, srcs, pick_images(cfg, 3), "test_direct_raw", route_mode="direct",
                          payload_kind="image_raw", verbose=False)
    assert res["ok"], res["errors"]
    for r in res["mission_rows"]:
        assert r["route"].count("->") == 1 and r["num_relays_MEASURED"] == 0
        assert r["payload_bytes_MEASURED"] == 224 * 224 * 3 and r["smashed_bytes_MEASURED"] == ""
        assert r["top1_matches_full_MEASURED"] and float(r["logits_max_abs_diff_vs_full_MEASURED"]) < 1e-3
        assert float(r["cpu_wait_s_MEASURED"]) >= 0
        d = math.dist(sw[r["source"]].pos, cfg["swarm"]["base_station_pos"])
        assert float(r["hop_distances_m_MODELED"]) == pytest.approx(d, abs=0.01)
