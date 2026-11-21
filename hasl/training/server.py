"""
hasl/training/server.py   - the Base Station TRAINER as its own process (Phase 4)

Receives smashed batches (with their multi-hot labels and the server version each drone last saw)
over its Node, and processes them in ARRIVAL order:

  async:  per request  tau = version - version_seen (MEASURED), alpha = 1/(1+tau)^gamma,
          backward(alpha * BCE), optimizer step, version + 1, gradient of the smashed data sent back
          along the REVERSE route as a normal packetised data message.
  sync:   barrier - wait until every drone's batch of this round has arrived, accumulate the mean of
          their losses, ONE optimizer step, version + 1, send each drone its gradient.

After the budget (async: n_updates, sync: n_rounds) every drone's next request is answered with "stop".

    python -m hasl.training.server <spec.json>
"""

import queue
import sys
import time

import numpy as np
import torch

from hasl.config import load_config
from hasl.network import protocol as P
from hasl.network.node import known_nodes
from hasl.network.node import BS, Node
from hasl.training.core import ServerCore
from hasl.training.model_parts import base_model, server_state, setup_server
from hasl.training.procs import dump, load_spec, ready_and_wait


def main(spec_path):
    spec = load_spec(spec_path)
    cfg = load_config()
    t = cfg["training"]
    torch.set_num_threads(t["bs_threads"])
    model = base_model(cfg)
    servers, opt = setup_server(model, cfg, sorted({d["cut"] for d in spec["drones"]}))
    core = ServerCore(servers, opt, gamma=spec["gamma"] if spec["mode"] == "async" else 0.0)
    n_dr, psize, timeout = len(spec["drones"]), cfg["network"]["packet_size_bytes"], t["update_timeout_s"]

    inbox = queue.Queue()

    def on_deliver(h, chunks, rec):
        payload, missing = P.reassemble(chunks, h)
        if missing or h.get("kind") != "smashed":
            raise RuntimeError(f"bad smashed message {h['msg_id']}")
        inbox.put((time.time(), h, payload))
        return {}

    node = Node(BS, cfg, known_nodes(spec["n_drones"]), energy=None, on_deliver=on_deliver,
                log=lambda s: print(s, flush=True)).start()

    def reply(h, kind, arr, extra):
        payload, dname, shape = P.tensor_to_bytes(arr)
        back = list(reversed(h["route"]))
        hdr = P.make_header(h["msg_id"] + 1, BS, back, h["cut"], payload, dname, shape, psize,
                            h["image_id"], list(reversed(h["hop_distances_m"])))
        hdr.update(kind=kind, ack=False, **extra)
        node.originate(hdr, payload)
        return len(payload)

    def tensors(h, payload):
        x = torch.from_numpy(P.bytes_to_tensor(payload, h["dtype"], h["shape"]).astype(np.float32))
        return x, torch.tensor(h["labels"], dtype=torch.float32)

    print(f"Base Station trainer ready: mode {spec['mode']}, gamma {core.gamma}, cuts {sorted(servers)}", flush=True)
    ready_and_wait()
    rows, rounds = [], []

    if spec["mode"] == "async":
        for u in range(spec["n_updates"]):
            t_arr, h, payload = inbox.get(timeout=timeout)
            t_begin = time.time()
            x, y = tensors(h, payload)
            t0 = time.perf_counter()
            g, info = core.async_update(x, y, h["cut"], h["version_seen"])
            t_srv = time.perf_counter() - t0
            nb = reply(h, "grad", g.numpy(), {"version": core.version, "tau": info["tau"], "alpha": info["alpha"]})
            rows.append({**info, "smashed_bytes": len(payload), "grad_bytes": nb, "update_idx": u, "drone": h["drone"], "tier": h["tier"], "cut": h["cut"],
                         "batch_idx": h["batch_idx"], "msg_fwd": h["msg_id"], "msg_back": h["msg_id"] + 1,
                         "t_arrival": t_arr, "t_begin": t_begin, "t_server_s": t_srv, "t_reply_sent": time.time(),
                         "queue_wait_s": t_begin - t_arr})
    else:
        order = [d["name"] for d in spec["drones"]]
        for r in range(spec["n_rounds"]):
            got = {}
            while len(got) < n_dr:
                t_arr, h, payload = inbox.get(timeout=timeout)
                if h["drone"] in got:
                    raise RuntimeError(f"{h['drone']} sent twice in round {r}")
                got[h["drone"]] = (t_arr, h, payload)
            t_ready = time.time()
            batch = [(*tensors(got[n][1], got[n][2]), got[n][1]["cut"], got[n][1]["version_seen"]) for n in order]
            t0 = time.perf_counter()
            if spec.get("sync_steps") == "per_drone":      # fair control: one step per drone batch
                grads, infos = core.sync_update_per_batch(batch)
            else:                                           # classic sync: one step per round
                grads, infos = core.sync_update(batch)
            t_srv = time.perf_counter() - t0
            for n, g, info in zip(order, grads, infos):
                t_arr, h, p_in = got[n]
                nb = reply(h, "grad", g.numpy(), {"version": info["version_after"], "tau": info["tau"], "alpha": 1.0})
                rows.append({**info, "smashed_bytes": len(p_in), "grad_bytes": nb, "update_idx": len(rows), "round": r, "drone": n, "tier": h["tier"], "cut": h["cut"],
                             "batch_idx": h["batch_idx"], "msg_fwd": h["msg_id"], "msg_back": h["msg_id"] + 1,
                             "t_arrival": t_arr, "t_begin": t_ready, "t_server_s": t_srv, "t_reply_sent": time.time(),
                             "queue_wait_s": t_ready - t_arr})
            first = min(v[0] for v in got.values())
            rounds.append({"round": r, "t_first_arrival": first, "t_ready": t_ready, "t_end": time.time(),
                           "server_s": t_srv, "slowest_drone": max(got, key=lambda n: got[n][0]),
                           "wait_s": {n: t_ready - got[n][0] for n in order}})

    stopped = set()
    while len(stopped) < n_dr:                     # answer every drone's next request with "stop"
        _, h, _ = inbox.get(timeout=timeout)
        reply(h, "stop", np.zeros(1, dtype=np.float32), {"version": core.version})
        stopped.add(h["drone"])
    time.sleep(1.0)
    node.stop()
    ckpt = f"{spec['ckpt_dir']}/{spec['run_id']}_server.pt"
    torch.save(server_state(model, cfg), ckpt)
    dump(f"{spec['out_dir']}/server.json", {"rows": rows, "rounds": rounds, "records": node.export_records(),
                                            "checkpoint": ckpt, "final_version": core.version})
    print(f"Base Station trainer finished: {len(rows)} updates, version {core.version}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
