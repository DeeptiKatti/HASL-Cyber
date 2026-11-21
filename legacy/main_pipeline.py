import os
import sys
import time
import subprocess

# Import Member 1 modules
from src.image_stitching import stitch_images
from src.compression import compress_image

def main():

    print("=" * 50)
    print("      HASL DRONE SWARM PIPELINE")
    print("=" * 50)

    print("\n[STEP 1] Image Stitching...")

    image_paths = [
        "dataset/DOTA/DOTAv1.5-1024/DOTAv1.5-1024/images/train/P0000_0_0.png",
        "dataset/DOTA/DOTAv1.5-1024/DOTAv1.5-1024/images/train/P0000_0_768.png",
        "dataset/DOTA/DOTAv1.5-1024/DOTAv1.5-1024/images/train/P0000_768_0.png",
        "dataset/DOTA/DOTAv1.5-1024/DOTAv1.5-1024/images/train/P0000_768_768.png"
    ]

    stitched_image = stitch_images(image_paths)

    if stitched_image is None:
        print(" Image stitching failed.")
        return

    print(" Stitching Complete!")

    print("\n[STEP 2] Compressing Image...")

    compressed_image = compress_image(stitched_image)

    if compressed_image is None:
        print(" Compression failed.")
        return

    print(" Compression Complete!")

    print("\n[STEP 3] Starting Base Station...")

    server_process = subprocess.Popen([
        sys.executable,
        "src/cyber_comm_backend.py",
        "0",
        "Base_Station"
    ])

    # Give the server a few seconds to start
    time.sleep(3)

    print("Base Station Started!")

    print("\n[STEP 4] Starting Drone Client...")

    client_process = subprocess.Popen([
        sys.executable,
        "src/cyber_comm_backend.py",
        "1",
        "Drone_1"
    ])

    print("Drone Client Started!")

    # Wait until both processes finish
    client_process.wait()
    server_process.wait()

    print("\n===================================")
    print("   HASL PIPELINE COMPLETED")
    print("===================================")

if __name__ == "__main__":
    main()