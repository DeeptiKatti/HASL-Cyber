from src.dataset import DOTADataset
from src.preprocess import transform

dataset = DOTADataset(
    "outputs/compressed_map.jpg",
    transform=transform
)

image, name = dataset[0]

print("Image Name:", name)
print("Image Shape:", image.shape)