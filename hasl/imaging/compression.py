"""
hasl/imaging/compression.py

JPEG-compresses an image with OpenCV.
(Moved from src/compression.py.)

Fix: the old version returned None, so main_pipeline.py always stopped
after this step with "Compression failed". It now returns a dict.

All sizes here are MEASURED (os.path.getsize on the real files).
Phase 1 replaces/extends this with a from-scratch encoder that exposes
DCT, quantisation and Huffman internals.
"""

import os

import cv2


def compress_image(input_path, output_path, quality=50):
    """
    Save `input_path` as a JPEG at `output_path` with the given quality.

    Returns None if the input cannot be read, otherwise:
        {"path", "quality", "original_bytes", "compressed_bytes", "compression_ratio"}
    original_bytes is the size of the input FILE (it may itself be compressed,
    e.g. the stitched map is already a JPEG).
    """
    image = cv2.imread(input_path)
    if image is None:
        print(f"Error: Could not read image: {input_path}")
        return None

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    ok = cv2.imwrite(output_path, image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        print(f"Error: Could not write JPEG: {output_path}")
        return None

    original_bytes = os.path.getsize(input_path)
    compressed_bytes = os.path.getsize(output_path)

    print("\nCompression Successful!")
    print(f"Original Size   : {original_bytes / 1024:.2f} KB")
    print(f"Compressed Size : {compressed_bytes / 1024:.2f} KB")
    print(f"Saved at        : {output_path}")

    return {
        "path": output_path,
        "quality": quality,
        "original_bytes": original_bytes,
        "compressed_bytes": compressed_bytes,
        "compression_ratio": original_bytes / compressed_bytes,
    }
