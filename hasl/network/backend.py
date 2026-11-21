"""
hasl/network/backend.py

Drone <-> Base Station socket communication (Phase 0 version).
Moved from src/cyber_comm_backend.py (original kept in legacy/).

STATUS — this file is TEMPORARY and gets rebuilt in Phase 3:
  * It still uses the July TOY model: a random 512-dim Linear "projector" +
    1-3 random Linear layers on the drone, and a randomly initialised
    Transformer layer + head on the Base Station. Nothing is trained, so the
    PREDICTED CLASS IS MEANINGLESS. The real ViT split is in hasl/models/split_vit.py.
  * One direct TCP connection; relays are NOT really forwarding yet.
  * pickle is still used over the socket (to be replaced in Phase 3).

Phase 0 fixes vs the old file:
  * source drone passed in by the caller (was hard-coded "Drone_2" in the routing call)
  * routing import works now (pso_routing SyntaxError fixed) -> no more silent fallback route
    (Phase 2: route now comes from the real PSO in hasl/swarm/routing.py)
  * clean shutdown: server exits after --max-clients clients or --idle-timeout seconds
  * prints "BASE_STATION_READY" once listening, so callers need no fixed sleep
  * REMOVED invented numbers: fallback input `torch.randn` + `random.uniform(120,450)` KB size,
    and the random `randint(2,5)` relay battery drain. If the image is missing we now fail loudly.
  * removed the 0.02 s sleep per "hop" print (it measured nothing)
  * removed `logits * staleness_penalty`: scaling logits never changes argmax, so it had no
    effect. alpha is still computed and logged; it will weight training updates in Phase 4.
  * CSV columns are labelled _MEASURED / _MODELED (see METRICS.md); paths from config
  * module import has no side effects (no CSV/folder creation, no model building)

CLI (normally started by experiments/run_mission.py):
    python -m hasl.network.backend 0 Base_Station [--max-clients N] [--idle-timeout S]
    python -m hasl.network.backend 1 Drone_1 [client_version]
"""

import argparse
import csv
import math
import os
import pickle
import random
import socket
import sys
import threading
import time
from datetime import datetime

import torch
import torch.nn as nn

from hasl.config import ensure_output_dirs, load_config
from hasl.swarm.swarm import build_swarm

READY_MARKER = "BASE_STATION_READY"

CSV_COLUMNS = [
    "timestamp",
    "source_drone",
    "tier",
    "route_path",
    "num_relays_MEASURED",            # counted from the chosen route
    "total_distance_m_MODELED",       # from assumed drone positions
    "socket_transfer_s_MEASURED",     # client send -> server finished receiving (loopback TCP)
    "link_delay_s_MODELED",           # sum over hops of (d * 1e-4 + 0.005), old July formula
    "client_compute_s_MEASURED",      # toy front-end forward pass on the drone
    "payload_bytes_MEASURED",         # bytes actually received by the server socket
    "jpeg_bytes_MEASURED",            # size of the compressed JPEG file on disk
    "start_battery_pct_MODELED",      # assumed starting battery (no energy accounting until Phase 3)
    "staleness_tau_MEASURED",         # server_version - client_version
    "alpha_MODELED",                  # 1 / (1 + tau)^gamma (not applied until Phase 4)
    "toy_prediction_class_MEANINGLESS",
]


def calculate_distance(pos1, pos2):
    return math.sqrt((pos1[0] - pos2[0]) ** 2 + (pos1[1] - pos2[1]) ** 2)


# ---------------------------------------------------------------- toy models (July, until Phase 3)
class TokenProjector(nn.Module):
    """Toy: projects each RGB pixel (3 values) to 512 dims. Random weights."""

    def __init__(self, in_channels=3, d_model=512):
        super().__init__()
        self.proj = nn.Linear(in_channels, d_model)

    def forward(self, x):
        return self.proj(x)


class DroneViTFrontEnd(nn.Module):
    """Toy drone front-end: 1-3 random Linear layers (NOT the real ViT)."""

    def __init__(self, d_model=512, num_layers=1):
        super().__init__()
        self.local_layers = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(num_layers)])

    def forward(self, x):
        for layer in self.local_layers:
            x = layer(x)
        return x


class EdgeTransformerServer(nn.Module):
    """Toy Base Station back-end: random Transformer layer + 5-class head (untrained)."""

    def __init__(self, d_model=512, num_classes=5):
        super().__init__()
        self.server_encoder = nn.TransformerEncoderLayer(d_model=d_model, nhead=8, batch_first=True)
        self.mlp_head = nn.Linear(d_model, num_classes)

    def forward(self, smashed_data):
        x = self.server_encoder(smashed_data)
        return self.mlp_head(x.mean(dim=1))


TOY_LAYERS_BY_TIER = {"Weak": 1, "Medium": 2, "Strong": 3}   # July toy model values


def _seed(cfg):
    random.seed(cfg["seeds"]["python"])
    torch.manual_seed(cfg["seeds"]["torch"])


# ---------------------------------------------------------------- Base Station
def run_edge_server(cfg=None, max_clients=None, idle_timeout=None):
    """
    Accept drone connections and process each one in its own thread (asynchronous).
    Stops after `max_clients` clients have been fully processed, or after
    `idle_timeout` seconds with no new connection. Returns number of clients handled.
    """
    cfg = cfg or load_config()
    _seed(cfg)
    ensure_output_dirs(cfg)
    swarm = build_swarm(cfg=cfg)
    bs_pos = tuple(cfg["swarm"]["base_station_pos"])
    gamma = cfg["async"]["staleness_gamma"]
    host, port = cfg["network"]["host"], cfg["network"]["port"]

    server_model = EdgeTransformerServer(d_model=512, num_classes=5).eval()
    state = {"version": 0, "handled": 0}
    lock = threading.Lock()

    csv_file = os.path.join(cfg["paths"]["logs"], "mission_log.csv")
    if not os.path.exists(csv_file):
        with open(csv_file, "w", newline="") as f:
            csv.writer(f).writerow(CSV_COLUMNS)

    print("==========================================================")
    print("      BASE STATION (Phase 0: toy model, predictions meaningless)")
    print(f"      Position: {bs_pos}   Listening on {host}:{port}")
    print("==========================================================")

    server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    if sys.platform != "win32":  # on Windows SO_REUSEADDR lets two servers share a port
        server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server_socket.bind((host, port))
    server_socket.listen(16)
    server_socket.settimeout(0.5)
    print(READY_MARKER, flush=True)

    def handle_client(client_socket):
        try:
            client_socket.settimeout(cfg["network"]["socket_timeout_s"])
            chunks = []
            while True:
                packet = client_socket.recv(65536)
                if not packet:
                    break
                chunks.append(packet)
            arrival_time = time.time()
            data = b"".join(chunks)
            payload = pickle.loads(data)

            route = payload["route_nodes"]
            total_distance, link_delay = 0.0, 0.0
            for cur, nxt in zip(route[:-1], route[1:]):
                p1 = bs_pos if cur == "Base_Station" else swarm[cur].pos
                p2 = bs_pos if nxt == "Base_Station" else swarm[nxt].pos
                d = calculate_distance(p1, p2)
                total_distance += d
                link_delay += d * 0.0001 + 0.005          # MODELED (July formula)

            socket_transfer = arrival_time - payload["sent_timestamp"]   # MEASURED

            with lock:
                tau = state["version"] - payload["client_version"]
                current_version = state["version"]
            alpha = 1.0 / (1.0 + tau) ** gamma

            with torch.no_grad():
                pred_class = torch.argmax(server_model(payload["smashed_tensor"]), dim=1).item()

            with lock:
                state["version"] += 1

            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            tensor_name = f"received_tensor_{payload['drone_name']}_{stamp}.pt"
            torch.save(payload["smashed_tensor"], os.path.join(cfg["paths"]["tensors"], tensor_name))

            row = [
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                payload["drone_name"], payload["drone_tier"], "->".join(route),
                len(route) - 2,
                f"{total_distance:.2f}", f"{socket_transfer:.6f}", f"{link_delay:.6f}",
                f"{payload['compute_time']:.6f}", len(data), payload["jpeg_bytes"],
                payload["battery"], tau, f"{alpha:.4f}", pred_class,
            ]
            with lock:
                with open(csv_file, "a", newline="") as f:
                    csv.writer(f).writerow(row)

            print("\n==========================================")
            print("         MISSION SUMMARY (Phase 0)        ")
            print("==========================================")
            print(f" Image          : {payload['image_name']} ({payload['jpeg_bytes']} bytes JPEG)  [MEASURED]")
            print(f" Route          : {' -> '.join(route)}")
            print(f" Relays         : {len(route) - 2}  [MEASURED count]")
            print(f" Distance       : {total_distance:.2f} m  [MODELED positions]")
            print(f" Payload        : {len(data)} bytes received  [MEASURED]")
            print(f" Socket transfer: {socket_transfer:.6f} s  [MEASURED, loopback TCP]")
            print(f" Link delay     : {link_delay:.6f} s  [MODELED]")
            print(f" Staleness tau  : {tau}  alpha = {alpha:.4f}  (not applied until Phase 4)")
            print(f" Toy prediction : class #{pred_class}  [MEANINGLESS: untrained toy model]")
            print(f" Tensor saved   : {tensor_name}")
            print(f" CSV row added  : {csv_file}")
            print("==========================================\n", flush=True)

            client_socket.sendall(pickle.dumps(
                {"status": "SUCCESS_ACK", "server_version": current_version, "class": pred_class}))
        except Exception as e:  # report, never hide
            print(f"Server Integration Error: {type(e).__name__}: {e}", flush=True)
        finally:
            client_socket.close()
            with lock:
                state["handled"] += 1

    threads = []
    last_activity = time.time()
    try:
        while True:
            with lock:
                handled = state["handled"]
            if max_clients is not None and handled >= max_clients:
                break
            if idle_timeout is not None and not any(t.is_alive() for t in threads) \
                    and time.time() - last_activity > idle_timeout:
                print(f"Base Station: idle for {idle_timeout} s, shutting down.")
                break
            try:
                client_sock, _ = server_socket.accept()
            except socket.timeout:
                continue
            last_activity = time.time()
            t = threading.Thread(target=handle_client, args=(client_sock,), daemon=True)
            t.start()
            threads.append(t)
    finally:
        for t in threads:
            t.join(timeout=cfg["network"]["socket_timeout_s"])
        server_socket.close()
        print(f"Base Station shut down cleanly after {state['handled']} client(s).", flush=True)
    return state["handled"]


# ---------------------------------------------------------------- Drone
def get_input_tokens(image_path, projector):
    """Load the JPEG with the project preprocessing and project to toy tokens [1, 196, 512]."""
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Input image not found: {image_path}")
    from hasl.data.preprocess import load_and_preprocess

    tensor = load_and_preprocess(image_path).unsqueeze(0)          # [1, 3, 224, 224]
    flattened = tensor.reshape(1, 3, -1).permute(0, 2, 1)          # [1, 50176, 3]
    with torch.no_grad():
        projected = projector(flattened)
    return projected[:, :196, :], os.path.getsize(image_path)


def run_drone_client(drone_name, client_version=0, image_path=None, cfg=None, route=None):
    """Run one drone: toy front-end -> choose route -> send to Base Station -> wait for ACK.
    Returns the ACK dict (or raises on failure)."""
    cfg = cfg or load_config()
    _seed(cfg)
    ensure_output_dirs(cfg)
    swarm = build_swarm(cfg=cfg)
    if drone_name not in swarm:
        raise ValueError(f"{drone_name} is not in the swarm ({len(swarm)} drones)")
    drone = swarm[drone_name]
    image_path = image_path or os.path.join(cfg["paths"]["figures"], "mission_compressed_map.jpg")
    bs_pos = tuple(cfg["swarm"]["base_station_pos"])

    print(f"[{drone_name}] ACTIVE | Tier: {drone.tier} | Position: {drone.pos} | "
          f"Battery: {drone.start_battery_pct:.0f}% (assumed start)")

    projector = TokenProjector(3, 512)
    local_model = DroneViTFrontEnd(512, TOY_LAYERS_BY_TIER[drone.tier]).eval()
    input_tokens, jpeg_bytes = get_input_tokens(image_path, projector)

    t0 = time.perf_counter()
    with torch.no_grad():
        smashed = local_model(input_tokens)
    compute_time = time.perf_counter() - t0

    if route is None:
        from hasl.swarm.routing import pso_route
        res = pso_route(
            drone_name,
            {n: d.pos for n, d in swarm.items()},
            {n: d.start_battery_pct for n, d in swarm.items()},
            bs_pos, cfg,
        )
        if not res.feasible:
            raise RuntimeError(f"{drone_name}: no route to the Base Station within comm range")
        route = res.route
        print(f"[{drone_name}] PSO route: {' -> '.join(route)} | relays {res.relays} | "
              f"{res.distance_m:.1f} m | F = {res.fitness:.2f} | converged at iteration {res.iterations_to_converge}")

    print(f"\n[{drone_name}] Planned route (relays do NOT forward yet; one direct TCP link until Phase 3):")
    for i, (a, b) in enumerate(zip(route[:-1], route[1:]), 1):
        print(f"   [Hop {i}] {a} -> {b}")

    payload = {
        "drone_name": drone_name,
        "drone_tier": drone.tier,
        "local_layers": TOY_LAYERS_BY_TIER[drone.tier],
        "smashed_tensor": smashed,
        "compute_time": compute_time,
        "client_version": client_version,
        "route_nodes": route,
        "image_name": os.path.basename(image_path),
        "jpeg_bytes": jpeg_bytes,
        "battery": drone.start_battery_pct,
    }

    host, port = cfg["network"]["host"], cfg["network"]["port"]
    with socket.create_connection((host, port), timeout=cfg["network"]["socket_timeout_s"]) as s:
        payload["sent_timestamp"] = time.time()
        t_send = time.perf_counter()
        s.sendall(pickle.dumps(payload))
        s.shutdown(socket.SHUT_WR)
        response = b""
        while True:
            chunk = s.recv(4096)
            if not chunk:
                break
            response += chunk
        rtt = time.perf_counter() - t_send
    if not response:
        raise ConnectionError("Base Station closed the connection without an ACK")
    ack = pickle.loads(response)
    print(f"[{drone_name}] ACK received: status={ack['status']} | send->ACK time {rtt:.6f} s [MEASURED] | "
          f"toy class #{ack['class']} [MEANINGLESS]", flush=True)
    return ack


# ---------------------------------------------------------------- CLI
def main(argv=None):
    p = argparse.ArgumentParser(description="HASL Phase 0 backend (toy model)")
    p.add_argument("rank", type=int, help="0 = Base Station, otherwise drone")
    p.add_argument("name")
    p.add_argument("client_version", type=int, nargs="?", default=0)
    p.add_argument("--max-clients", type=int, default=None)
    p.add_argument("--idle-timeout", type=float, default=None)
    p.add_argument("--image", default=None)
    args = p.parse_args(argv)

    if args.rank == 0:
        run_edge_server(max_clients=args.max_clients, idle_timeout=args.idle_timeout)
    else:
        run_drone_client(args.name, args.client_version, image_path=args.image)


if __name__ == "__main__":
    main()
