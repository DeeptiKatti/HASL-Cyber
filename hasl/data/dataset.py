"""
dataset.py

Custom PyTorch Dataset for the DOTA v1.5 dataset
OR a single stitched/compressed image.
"""

import os
from PIL import Image
from torch.utils.data import Dataset


class DOTADataset(Dataset):
    """
    Loads either:
    1. A directory of DOTA images
    2. A single image (stitched/compressed)
    """

    def __init__(self, image_path, transform=None):
        self.transform = transform

        # Case 1: Input is a folder
        if os.path.isdir(image_path):
            self.images = sorted([
                os.path.join(image_path, img)
                for img in os.listdir(image_path)
                if img.lower().endswith((".png", ".jpg", ".jpeg"))
            ])

        # Case 2: Input is a single image
        elif os.path.isfile(image_path):
            self.images = [image_path]

        else:
            raise ValueError(f"Invalid path: {image_path}")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):

        image_path = self.images[idx]
        image_name = os.path.basename(image_path)

        image = Image.open(image_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, image_name