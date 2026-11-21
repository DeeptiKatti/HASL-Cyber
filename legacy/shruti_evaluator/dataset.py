import os
from PIL import Image
from torch.utils.data import Dataset

class DOTADataset(Dataset):
    def __init__(self, image_dir, transform=None):
        """
        Custom Dataset for DOTA images.

        Args:
            image_dir (str): Path to image folder.
            transform (callable): Image preprocessing transforms.
        """
        self.image_dir = image_dir
        self.transform = transform

        self.images = sorted([
            img for img in os.listdir(image_dir)
            if img.lower().endswith((".jpg", ".jpeg", ".png"))
        ])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image_name = self.images[idx]
        image_path = os.path.join(self.image_dir, image_name)

        image = Image.open(image_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, image_name