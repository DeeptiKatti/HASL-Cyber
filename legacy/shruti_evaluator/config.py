# config.py

# DOTA Dataset Preprocessing specs from Member 1
BATCH_SIZE = 16
NUM_PATCHES = 196
FEATURE_DIM = 512

# Network configuration matching Member 2's backend
SERVER_IP = "127.0.0.1"
PORT = 65432

# Heterogeneous Drone Profiles
DRONE_PROFILES = {
    "Weak_Drone": {
        "local_layers": 1,
        "cpu_power": 2.0,      # Watts
        "tx_power": 1.2,       # Watts
        "base_compute": 0.005  # Faster baseline representing optimized on-device inference
    },
    "Medium_Drone": {
        "local_layers": 2,
        "cpu_power": 3.5,
        "tx_power": 1.5,
        "base_compute": 0.003
    },
    "Strong_Drone": {
        "local_layers": 3,
        "cpu_power": 5.0,
        "tx_power": 2.0,
        "base_compute": 0.0015
    }
}