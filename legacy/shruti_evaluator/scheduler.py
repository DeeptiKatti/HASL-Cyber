# scheduler.py
from config import DRONE_PROFILES

class ResourceScheduler:
    def __init__(self):
        self.profiles = DRONE_PROFILES

    def allocate_resources(self, drone_name, battery_level):
        """
        Dynamically adjusts layers based on battery health and hardware profile.
        If battery gets low (< 20%), offloads more layers to the edge server.
        """
        base_layers = self.profiles[drone_name]["local_layers"]
        
        # Adaptive Battery-Saving Logic
        if battery_level < 20.0:
            assigned_layers = max(1, base_layers - 1)
        else:
            assigned_layers = base_layers
            
        return assigned_layers