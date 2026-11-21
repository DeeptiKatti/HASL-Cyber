"""
hasl/training/drone_worker.py   - ONE training drone as its own process (Phase 4)

  * own torch thread count = its tier's torch_threads (emulated hardware), own Node (own sockets)
  * caches its disjoint shard of DOTA images (uint8 224x224) before training starts (not timed)
  * loop: client forward (MEASURED) -> smashed data to the Base Station along its PSO route (TCP,
    hop by hop) -> wait for the gradient message on the reverse route -> client backward + AdamW step
    (MEASURED) -> next batch. Stops when the Base Station replies "stop".
  * owns its own battery (MODELED energy for compute and radio); dumps everything to JSON at the end.
  * straggler scenario (spec["straggler"], only for the named drone): sleeps its own MODELED air delay
    ("emulated air delay") before each smashed send and after each gradient arrival - outside the timed
    forward / backward, so the MODELED replay (which adds the air delay itself) does not count it twice.

    python -m hasl.training.drone_worker <spec.json> <Drone_k>
"""

import queue
import sys
import time

import numpy as np
import torch

from hasl.config import load_config
from hasl.data.dota_multilabel import load_uint8, read_multihot, to_tensor_batch
from hasl.network import protocol as P
from hasl.network.node import known_nodes
from hasl.network.node import Node
from hasl.swarm.energy import compute_energy_j
from hasl.swarm.state import SwarmState
from hasl.training.model_parts import base_model, drone_state, setup_drone
from hasl.training.procs import dump, load_spec, msg_ids, ready_and_wait


def main(spec_path, name):
    spec = load_spec(spec_path)
    cfg = load_config()
    t = cfg["training"]
    d = next(x for x in spec["drones"] if x["name"] == name)
    di = [x["name"] for x in spec["drones"]].index(name)
    torch.set_num_threads(d["threads"])
    torch.manual_seed(t["seed"] + di)

    dm, opt = setup_drone(base_model(cfg), d["cut"], cfg)
    imgs = np.stack([load_uint8(p) for p, _, _ in d["shard"]])
    ys = np.stack([read_multihot(lab) for _, lab, _ in d["shard"]]).astype(np.float32)
    state = SwarmState.fresh(spec["n_drones"], cfg)
    cpu_w = cfg["tiers"][d["tier"]]["cpu_power_w"]
    psize, B = cfg["network"]["packet_size_bytes"], t["batch_size"]

    inbox = queue.Queue()

    def on_deliver(h, chunks, rec):
        payload, missing = P.reassemble(chunks, h)
        if missing:
            raise RuntimeError(f"gradient message {h['msg_id']} incomplete ({len(missing)} packets)")
        inbox.put((h, payload, rec))
        return {}

    node = Node(name, cfg, known_nodes(spec["n_drones"]), energy=state.consume, on_deliver=on_deliver,
                log=lambda s: print(s, flush=True)).start()
    print(f"{name} ({d['tier']}, cut {d['cut']}, {d['threads']} threads) ready: shard {len(imgs)} images, "
          f"route {' -> '.join(d['route'])}", flush=True)
    ready_and_wait()

    # straggler scenario: ONLY this drone sleeps its own MODELED air delay (labelled "emulated air delay")
    strag = spec.get("straggler") or {}
    sleep_fwd = strag.get("sleep_fwd_s", 0.0) if strag.get("drone") == name else 0.0
    sleep_back = strag.get("sleep_back_s", 0.0) if strag.get("drone") == name else 0.0
    if sleep_fwd or sleep_back:
        print(f"{name} is the STRAGGLER: emulated air delay (sleep of MODELED value) {sleep_fwd:.2f} s before "
              f"each smashed send, {sleep_back:.2f} s after each gradient arrival", flush=True)

    def emulated_air(seconds):
        if not seconds:
            return 0.0
        t0 = time.perf_counter()
        time.sleep(seconds)
        return time.perf_counter() - t0

    rng = np.random.default_rng(t["seed"] + 100 + di)
    order, pos, b, version_seen, rows, stop_info = rng.permutation(len(imgs)), 0, 0, 0, [], None
    while True:
        if pos + B > len(order):                          # next epoch over the shard
            order, pos = rng.permutation(len(imgs)), 0
        idx = order[pos:pos + B]
        pos += B
        x, y = to_tensor_batch(imgs[idx]), ys[idx]
        mf, mg = msg_ids(di, b)
        rec_f = node.record(mf, "source", 0)
        t_start = time.time()
        t0 = time.perf_counter()
        z = dm(x)
        t_fwd = time.perf_counter() - t0
        node.spend(rec_f, compute_energy_j(cpu_w, t_fwd), "compute")
        payload, dname, shape = P.tensor_to_bytes(z.detach().numpy())
        if sleep_fwd and len(payload) != strag["payload_bytes"]:
            raise RuntimeError(f"straggler sleep assumed {strag['payload_bytes']} B, message is {len(payload)} B")
        header = P.make_header(mf, name, d["route"], d["cut"], payload, dname, shape, psize, f"{name}_b{b}", d["hops"])
        header.update(kind="smashed", ack=False, labels=y.astype(int).tolist(), version_seen=version_seen,
                      batch_idx=b, drone=name, tier=d["tier"])
        slept_fwd = emulated_air(sleep_fwd)               # outside the timed compute (no double count)
        t_send = time.time()
        node.originate(header, payload)
        h, gp, rec_g = inbox.get(timeout=t["update_timeout_s"])
        t_grad = time.time()
        slept_back = emulated_air(sleep_back) if h.get("kind") == "grad" else 0.0
        if h.get("kind") == "stop":
            stop_info = {"batch_idx": b, "msg_fwd": mf, "msg_back": h["msg_id"], "t_start": t_start,
                         "t_fwd_s": t_fwd, "t_stop_received": t_grad}
            break
        if h.get("kind") != "grad" or h["msg_id"] != mg:
            raise RuntimeError(f"unexpected reply {h.get('kind')} {h['msg_id']} (wanted {mg})")
        g = torch.from_numpy(P.bytes_to_tensor(gp, h["dtype"], h["shape"]).astype(np.float32))
        t0 = time.perf_counter()
        z.backward(g)
        opt.step()
        opt.zero_grad(set_to_none=True)
        t_bwd = time.perf_counter() - t0
        node.spend(rec_g, compute_energy_j(cpu_w, t_bwd), "compute")
        rows.append({"drone": name, "batch_idx": b, "msg_fwd": mf, "msg_back": mg, "t_start": t_start,
                     "t_send": t_send, "t_grad_received": t_grad, "t_client_fwd_s": t_fwd, "t_client_bwd_s": t_bwd,
                     "version_seen_sent": version_seen, "version_after": h["version"],
                     "sleep_fwd_s": slept_fwd, "sleep_back_s": slept_back})
        version_seen = h["version"]
        b += 1

    time.sleep(0.5)
    node.stop()
    ckpt = f"{spec['ckpt_dir']}/{spec['run_id']}_{name}.pt"
    torch.save(drone_state(dm), ckpt)
    me = state.drones[name]
    dump(f"{spec['out_dir']}/{name}.json", {
        "rows": rows, "stop": stop_info, "records": node.export_records(), "checkpoint": ckpt,
        "state": {name: {"energy_used_j": me.energy_used_j, "breakdown": state.breakdown[name],
                         "battery_pct": me.battery_pct, "start_battery_pct": me.start_battery_pct}}})
    print(f"{name} finished: {len(rows)} updates", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
