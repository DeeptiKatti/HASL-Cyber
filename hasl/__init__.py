"""
HASL / HEAR-ViT: Heterogeneity-Aware Energy-Efficient Asynchronous Split Learning
for UAV Swarms using Vision Transformers.

Sub-packages:
    hasl.data      dataset, preprocessing, dataloaders (DOTA v1.5)
    hasl.imaging   image stitching and JPEG compression
    hasl.models    real timm ViT-B/16 and its client/server split
    hasl.swarm     drones, swarm generation, battery-aware scheduler, routing, energy model
    hasl.network   socket communication between drones and the Base Station
    hasl.viz       all plotting (saves files, never opens windows)
"""

from hasl.config import PROJECT_ROOT, load_config  # noqa: F401
