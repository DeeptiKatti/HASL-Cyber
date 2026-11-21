# drone.py
import torch
import time
import random
from config import DRONE_PROFILES

class EvaluatedDrone:
    def __init__(self, name):
        self.name = name
        self.profile = DRONE_PROFILES[name]
        self.battery = 100.0  # Percentage
        
    def execute_live_step(self, assigned_layers, image_tensor):
        """
        Runs actual tensor operations representing ViT layer execution 
        and measures precise system elapsed time using live time.time() clocks.
        """
        # 1. MEASURE COMPUTATION TIME (Live CPU Execution)
        start_compute = time.time()
        
        # Simulate processing the tensor through the allocated number of layers
        # Using a dummy matrix multiplication that scales with the layer count
        x = image_tensor.view(image_tensor.size(0), -1)  # Flatten
        for _ in range(assigned_layers):
            # PyTorch operations representing local split model execution
            linear_layer = torch.nn.Linear(x.size(1), 512)
            x = torch.relu(linear_layer(x))
            
        # Optional: tiny sleep to mimic heavier nested transformer architectures
        time.sleep(self.profile["base_compute"] * assigned_layers)
        
        measured_compute_time = time.time() - start_compute
        
        # 2. MEASURE TRANSMISSION LATENCY (Live Network Hook simulation)
        start_network = time.time()
        
        # Mimic Shruti's socket connection latency and payload transfer overhead
        # Weak drones experience worse signal strength/retransmission delays
        if self.name == "Weak_Drone":
            network_delay = random.uniform(0.04, 0.08)
        elif self.name == "Medium_Drone":
            network_delay = random.uniform(0.02, 0.04)
        else:
            network_delay = random.uniform(0.005, 0.015)
            
        time.sleep(network_delay)
        measured_network_time = time.time() - start_network
        
        total_latency = measured_compute_time + measured_network_time
        
        # 3. DYNAMIC ENERGY CALCULATION
        energy_compute = measured_compute_time * self.profile["cpu_power"]
        energy_tx = measured_network_time * self.profile["tx_power"]
        total_energy_joules = energy_compute + energy_tx
        
        # Scale battery drainage relative to physical consumption
        battery_drain = (total_energy_joules / 15.0)
        self.battery = max(0.0, self.battery - battery_drain)
        
        return {
            "compute_time": measured_compute_time,
            "network_time": measured_network_time,
            "total_latency": total_latency,
            "energy_spent": total_energy_joules,
            "battery_level": self.battery
        }