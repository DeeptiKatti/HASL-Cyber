# dataloader.py
import os
from torch.utils.data import DataLoader
from dataset import DOTADataset
from preprocess import transform

# Point directly to the folder in your sidebar
train_dir = "./DOTA/test/images"

# Safety verification check
if not os.path.exists(train_dir) or len(os.listdir(train_dir)) == 0:
    raise FileNotFoundError(
        f"VS Code cannot find images! Ensure your raw images are pasted inside: {os.path.abspath(train_dir)}"
    )

# Initialize the DOTA Dataset and Loader using Member 1's classes
train_dataset = DOTADataset(
    image_dir=train_dir,
    transform=transform
)

train_loader = DataLoader(
    train_dataset,
    batch_size=16,
    shuffle=True,
    num_workers=0
)