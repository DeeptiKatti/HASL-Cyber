"""
hasl/imaging/stitching.py

Stitches overlapping aerial tiles into one map with OpenCV's Stitcher.
(Moved from src/image_stitching.py. Behaviour unchanged; output folder now
comes from the caller / config instead of a hard-coded "outputs/".)
"""

import os

import cv2


def stitch_images(image_path_list, output_path):
    """
    Stitch the images and save the result to `output_path`.
    Returns output_path on success, None on failure (same contract as before).
    """
    images = [cv2.imread(path) for path in image_path_list]
    images = [img for img in images if img is not None]

    if len(images) < 2:
        print("Need at least 2 valid images for stitching.")
        return None

    stitcher = cv2.Stitcher_create(cv2.Stitcher_PANORAMA)
    status, stitched_image = stitcher.stitch(images)

    if status == cv2.Stitcher_OK:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        cv2.imwrite(output_path, stitched_image)
        print("Image Stitching Successful!")
        print(f"Saved at: {output_path}")
        return output_path

    print(f"Stitching failed with status code: {status}")
    return None
