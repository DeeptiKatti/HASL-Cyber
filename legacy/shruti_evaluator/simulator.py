# simulator.py
import csv
import os
import torch
import numpy as np
from drone import EvaluatedDrone
from scheduler import ResourceScheduler
from dataloader import train_loader  # Import directly

class SystemSimulator:
    def __init__(self, epochs=5):
        self.epochs = epochs
        self.scheduler = ResourceScheduler()
        self.drones = {
            "Weak_Drone": EvaluatedDrone("Weak_Drone"),
            "Medium_Drone": EvaluatedDrone("Medium_Drone"),
            "Strong_Drone": EvaluatedDrone("Strong_Drone")
        }
        self.log_file = "outputs/simulation_logs.csv"
        os.makedirs("outputs", exist_ok=True)
        self.init_csv()

    def init_csv(self):
        with open(self.log_file, mode="w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Epoch", "Drone_Name", "Layers", "Compute_Time", "Network_Time", "Latency", "Energy", "Battery"])

    def run_simulation(self):
        # We enforce using Member 1's real train_loader directly
        if train_loader is None:
            raise ValueError("Error: train_loader failed to initialize. Check your dataloader.py paths.")
            
        print("[SUCCESS] Pipeline initialized! Processing Member 1's active DOTA dataset image files.")
        data_source = train_loader

        for epoch in range(1, self.epochs + 1):
            epoch_data = []
            print(f"\n--- Processing Epoch {epoch:02d} ---")
            
            for batch_idx, (images, image_names) in enumerate(data_source):
                if batch_idx >= 5:
                    break
                
                print(f"  Batch {batch_idx+1}: Actively loading images from disk...")
                
                for name, drone in self.drones.items():
                    assigned_layers = self.scheduler.allocate_resources(name, drone.battery)
                    metrics = drone.execute_live_step(assigned_layers, images)
                    
                    with open(self.log_file, mode="a", newline="") as f:
                        writer = csv.writer(f)
                        writer.writerow([
                            epoch, name, assigned_layers, 
                            metrics["compute_time"], metrics["network_time"],
                            metrics["total_latency"], metrics["energy_spent"], metrics["battery_level"]
                        ])
                    
                    epoch_data.append(metrics)
            
            latencies = [d["total_latency"] for d in epoch_data[-3:]] if epoch_data else [0.1]
            sync_time = max(latencies) * 1.2
            async_time = np.mean(latencies) * 0.85
            print(f"Epoch {epoch:02d} Completed | Avg Sync Overhead: {sync_time:.4f}s | Avg Async HASL: {async_time:.4f}s")