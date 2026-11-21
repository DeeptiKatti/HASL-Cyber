"""
hasl/viz/plots.py

All plotting for the project. Figures are SAVED to files only.
(Moved from src/graphs.py.)

Fix: the old plot_pso_network() called plt.show(), which blocks the program
until the window is closed (and would hang the backend). We use the
non-interactive "Agg" backend and only savefig().
"""

import os

import matplotlib

matplotlib.use("Agg")  # no GUI windows, ever
import matplotlib.pyplot as plt  # noqa: E402


def plot_pso_network(drone_positions, route, base_station, output_path):
    """Plot all drones, the Base Station, and the selected route; save to output_path."""
    fig, ax = plt.subplots(figsize=(8, 8))

    for drone, pos in drone_positions.items():
        ax.scatter(pos[0], pos[1], s=80)
        ax.text(pos[0] + 5, pos[1] + 5, drone, fontsize=8)

    ax.scatter(base_station[0], base_station[1], marker="*", s=300, label="Base Station")
    ax.text(base_station[0] + 5, base_station[1] + 5, "Base Station", fontsize=10, fontweight="bold")

    for i in range(len(route) - 1):
        p1 = base_station if route[i] == "Base_Station" else drone_positions[route[i]]
        p2 = base_station if route[i + 1] == "Base_Station" else drone_positions[route[i + 1]]
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], linewidth=2)

    ax.set_title("Selected Communication Route")
    ax.set_xlabel("X Position (m)")
    ax.set_ylabel("Y Position (m)")
    ax.grid(True)
    ax.legend()

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)
    return output_path
