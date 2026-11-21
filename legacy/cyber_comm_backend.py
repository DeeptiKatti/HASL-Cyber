import socket
import sys
import threading
import time
import pickle
import os
import csv
import math
import random
from datetime import datetime
import torch
import torch.nn as nn

import random

random.seed(42)

# ==========================================
# 1. DETERMINISTIC SEEDS & SYSTEM CONFIG
# ==========================================
random.seed(42)
torch.manual_seed(42)

SERVER_HOST = '127.0.0.1'
SERVER_PORT = 29500
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

BASE_STATION_POS = (250, 250)

# Generate 15 Heterogeneous Drones with Spatial (x,y) Positions
DRONES_SWARM = {}
for i in range(1, 16):
    d_name = f"Drone_{i}"
    tier, layers = ("Weak", 1) if i % 3 == 1 else (("Medium", 2) if i % 3 == 2 else ("Strong", 3))
    
    DRONES_SWARM[d_name] = {
        "tier": tier,
        "layers": layers,
        "battery": random.randint(65, 100),
        "pos": (random.randint(0, 500), random.randint(0, 500)),
        "status": "SLEEP"
    }

def get_drone_config(drone_name):
    return DRONES_SWARM.get(drone_name, {
        "tier": "Medium", "layers": 2, "battery": 80, 
        "pos": (random.randint(0, 500), random.randint(0, 500)), "status": "SLEEP"
    })

def calculate_distance(pos1, pos2):
    """Euclidean distance calculation between spatial 2D coordinates."""
    return math.sqrt((pos1[0] - pos2[0])**2 + (pos1[1] - pos2[1])**2)

# ==========================================
# 2. NEURAL ARCHITECTURES & GLOBAL PROJECTOR
# ==========================================
class TokenProjector(nn.Module):
    """Persistent Linear Patch Embedding Engine."""
    def __init__(self, in_channels=3, d_model=512):
        super().__init__()
        self.proj = nn.Linear(in_channels, d_model)
        
    def forward(self, x):
        return self.proj(x)

GLOBAL_PROJECTOR = TokenProjector(in_channels=3, d_model=512)

class DroneViTFrontEnd(nn.Module):
    """Client Split Learning Front-End Transformer."""
    def __init__(self, d_model=512, num_layers=1):
        super().__init__()
        self.local_layers = nn.ModuleList([
            nn.Linear(d_model, d_model) for _ in range(num_layers)
        ])

    def forward(self, x):
        for layer in self.local_layers: 
            x = layer(x)
        return x

class EdgeTransformerServer(nn.Module):
    """Base Station Back-End Transformer Processing Server."""
    def __init__(self, d_model=512, num_classes=5):
        super().__init__()
        self.server_encoder = nn.TransformerEncoderLayer(d_model=d_model, nhead=8, batch_first=True)
        self.mlp_head = nn.Linear(d_model, num_classes)

    def forward(self, smashed_data):
        x = self.server_encoder(smashed_data)
        return self.mlp_head(x.mean(dim=1))

# Initialize Server Resources
global_server_model = EdgeTransformerServer(d_model=512, num_classes=5)
server_global_version = 0
version_lock = threading.Lock()
csv_lock = threading.Lock()

# Persistent Mission CSV Logging Setup
CSV_FILE = os.path.join(OUTPUT_DIR, "mission_log.csv")
if not os.path.exists(CSV_FILE):
    with open(CSV_FILE, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            "Timestamp", "Source_Drone", "Tier", "Route_Path", 
            "Total_Distance_m", "Calculated_Latency_s", "Compressed_Size_KB", 
            "Remaining_Battery", "Staleness", "Prediction_Class"
        ])

# ==========================================
# 3. MASTER BASE STATION (SERVER INTEGRATION)
# ==========================================
def run_edge_server():
    global server_global_version
    print("==========================================================")
    print("      MASTER BASE STATION: Swarm Integration Engine       ")
    print(f"      Base Station Spatial Position: {BASE_STATION_POS}  ")
    print("==========================================================")
    
    server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server_socket.bind((SERVER_HOST, SERVER_PORT))
    server_socket.listen(5)
    
    def handle_client_async(client_socket):
        global server_global_version
        try:
            arrival_time = time.time()
            
            data_buffer = b""
            while True:
                packet = client_socket.recv(8192)
                if not packet: break
                data_buffer += packet
            
            payload = pickle.loads(data_buffer)
            drone_name = payload["drone_name"]
            drone_tier = payload["drone_tier"]
            local_layers = payload["local_layers"]
            smashed_tensor = payload["smashed_tensor"]
            drone_version = payload["client_version"]
            drone_comp_time = payload["compute_time"]
            route_nodes = payload["route_nodes"]
            image_name = payload["image_name"]
            compressed_size = payload["compressed_size"]
            battery = payload["battery"]
            
            # Physics-Based Multi-Hop Latency & Distance Calculation
            total_distance = 0.0
            total_net_delay = 0.0
            relay_energy_log = {}
            
            for i in range(len(route_nodes) - 1):
                curr_node = route_nodes[i]
                next_node = route_nodes[i+1]
                
                pos_curr = DRONES_SWARM[curr_node]["pos"] if curr_node in DRONES_SWARM else (0,0)
                pos_next = BASE_STATION_POS if next_node == "Base_Station" else DRONES_SWARM.get(next_node, {}).get("pos", (250,250))
                
                hop_dist = calculate_distance(pos_curr, pos_next)
                total_distance += hop_dist
                
                hop_latency = (hop_dist * 0.0001) + 0.005
                total_net_delay += hop_latency
                
                if curr_node in DRONES_SWARM:
                    DRONES_SWARM[curr_node]["battery"] = max(5, DRONES_SWARM[curr_node]["battery"] - random.randint(2, 5))
                    DRONES_SWARM[curr_node]["status"] = "ACTIVE (RELAY)"
                    relay_energy_log[curr_node] = f"{DRONES_SWARM[curr_node]['battery']}%"

            total_transit_time = (arrival_time - payload["sent_timestamp"]) + total_net_delay

            # Versioning and Staleness Penalties
            with version_lock:
                current_server_version = server_global_version
            
            staleness = current_server_version - drone_version
            staleness_penalty = 1.0 / (1.0 + staleness)
            
            # Server AI Inference Execution
            with torch.no_grad():
                raw_predictions = global_server_model(smashed_tensor)
                compensated_predictions = raw_predictions * staleness_penalty
                pred_class = torch.argmax(compensated_predictions, dim=1).item()
            
            with version_lock:
                server_global_version += 1

            # Save Timestamped Tensor Artifact
            time_stamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
            tensor_filename = f"received_tensor_{drone_name}_{time_stamp_str}.pt"
            tensor_path = os.path.join(OUTPUT_DIR, tensor_filename)
            torch.save(smashed_tensor, tensor_path)
            
            # Mission CSV Data Logging
            with csv_lock:
                with open(CSV_FILE, mode='a', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow([
                        datetime.now().strftime("%H:%M:%S"), drone_name, drone_tier, 
                        "->".join(route_nodes), f"{total_distance:.2f}", f"{total_transit_time:.4f}", 
                        f"{compressed_size:.2f}", f"{battery}%", staleness, pred_class
                    ])
            
            # Formatted Mission Summary Console Card
            formatted_route = "\n      ↓\n".join(route_nodes)
            print("\n==========================================")
            print("         MISSION COMPLETE SUMMARY         ")
            print("==========================================")
            print(f" Image Patch   : {image_name} ({compressed_size:.2f} KB)")
            print(f" Route Path    :\n{formatted_route}")
            print("------------------------------------------")
            print(f" Prediction    : Class #{pred_class}")
            print(f" Total Latency : {total_transit_time:.4f} s")
            print(f" Battery Left  : {battery}% (Relays: {relay_energy_log})")
            print(f" Tensor Saved  : ✓ ({tensor_filename})")
            print(f" CSV Saved     : ✓ (mission_log.csv)")
            print("==========================================\n")
            
            # Send Two-Way Server Acknowledgment (ACK Packet) back to Client
            ack_msg = pickle.dumps({"status": "SUCCESS_ACK", "server_version": current_server_version, "class": pred_class})
            client_socket.sendall(ack_msg)
            
        except Exception as e:
            print(f"Server Integration Error: {e}")
        finally:
            client_socket.close()

    while True:
        client_sock, client_addr = server_socket.accept()
        threading.Thread(target=handle_client_async, args=(client_sock,), daemon=True).start()

# ==========================================
# 4. IMAGE EMBEDDING & TOKEN ENGINE (DEEPTI INTEGRATION)
# ==========================================
def get_input_tokens(image_path="outputs/compressed_map.jpg"):
    """Loads image using Deepti's preprocessing module and projects into ViT patches [1, 196, 512]."""
    if os.path.exists(image_path):
        try:
            # 1. Integrate Deepti's preprocessing interface
            from preprocess import load_and_preprocess
            
            # load_and_preprocess returns tensor shape [3, 224, 224] -> unsqueeze(0) converts it to [1, 3, 224, 224]
            tensor = load_and_preprocess(image_path).unsqueeze(0)
            
            # Flatten & Project to ViT patches [1, 196, 512]
            flattened = tensor.reshape(1,3,-1).permute(0,2,1)
            projected = GLOBAL_PROJECTOR(flattened)
            
            return projected[:, :196, :], os.path.getsize(image_path) / 1024.0
        except Exception as e:
            print(f"Note: Preprocessing module fallback active ({e})")
            
    return torch.randn(1, 196, 512), random.uniform(120.0, 450.0)

# ==========================================
# 5. DRONE CLIENT MODULE (SHRUTI INTEGRATION)
# ==========================================
def run_drone_client(drone_name, mock_client_version, pso_route=None, image_path="outputs/compressed_map.jpg"):
    d_config = get_drone_config(drone_name)
    assigned_layers = d_config["layers"]
    drone_tier = d_config["tier"]
    battery = d_config["battery"]
    drone_pos = d_config["pos"]
    
    DRONES_SWARM[drone_name]["status"] = "ACTIVE (SOURCE)"
    print(f"[{drone_name}] ACTIVE | Tier: {drone_tier} | Position: {drone_pos} | Battery: {battery}%")
    
    local_model = DroneViTFrontEnd(d_model=512, num_layers=assigned_layers)
    local_model.eval()
    
    input_tokens, compressed_size_kb = get_input_tokens(image_path)
    
    start_drone_comp = time.time()
    with torch.no_grad():
        smashed_data_tensor = local_model(input_tokens)
    drone_compute_time = time.time() - start_drone_comp
    
    # 2. Integrate Shruti's PSO Routing interface with full swarm state
    if pso_route is None:
        try:
            from pso_routing import find_optimal_route
            
            drone_positions = {}
            battery_levels = {}
            for drone, cfg in DRONES_SWARM.items():
                drone_positions[drone] = cfg["pos"]
                battery_levels[drone] = cfg["battery"]
                
            pso_route = find_optimal_route(
                source_drone="Drone_2",
                drone_positions=drone_positions,
                battery_levels=battery_levels,
                base_station=BASE_STATION_POS
            )

            if pso_route[-1] != "Base_Station":
                pso_route.append("Base_Station")

        except Exception as e:
            print(f"Note: Routing fallback active ({e})")
            pso_route = [drone_name, "Drone_4", "Drone_9", "Base_Station"]

    # Client-side Terminal Hop-by-Hop Multi-Hop Relay Simulation Log
    print(f"\n[{drone_name}] Initiating Multi-Hop Transmission Path:")
    for i in range(len(pso_route) - 1):
        hop_src = pso_route[i]
        hop_dst = pso_route[i+1]
        print(f"   ↳ [Hop {i+1}] Packet Forwarding: {hop_src} ---> {hop_dst}...")
        time.sleep(0.02)
        
    payload = {
        "drone_name": drone_name,
        "drone_tier": drone_tier,
        "local_layers": assigned_layers,
        "smashed_tensor": smashed_data_tensor,
        "compute_time": drone_compute_time,
        "client_version": mock_client_version,
        "sent_timestamp": time.time(),
        "route_nodes": pso_route,
        "image_name": os.path.basename(image_path),
        "compressed_size": compressed_size_kb,
        "battery": battery
    }
    
    # Transmit via Socket and Wait for Server ACK
    try:
        client_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        client_socket.connect((SERVER_HOST, SERVER_PORT))
        client_socket.sendall(pickle.dumps(payload))
        client_socket.shutdown(socket.SHUT_WR)
        
        response_data = client_socket.recv(4096)
        if response_data:
            ack_payload = pickle.loads(response_data)
            print(f"[{drone_name}] SUCCESS: Two-Way ACK Received! Base Station Processed Class #{ack_payload['class']}\n")
        client_socket.close()
    except ConnectionRefusedError:
        print("Connection to Server failed. Ensure Edge Server is running.")

# ==========================================
# 6. CLI ENTRY POINT
# ==========================================
if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python cyber_communication_backend.py [rank] [name] [optional_version]")
        print("   - Base Station: python cyber_communication_backend.py 0 Base_Station")
        print("   - Drone Client: python cyber_communication_backend.py 1 Drone_1")
        sys.exit(1)
        
    target_rank = int(sys.argv[1])
    target_name = sys.argv[2]
    client_version_tag = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    
    if target_rank == 0:
        run_edge_server()
    else:
        run_drone_client(target_name, client_version_tag)