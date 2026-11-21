from torchvision import transforms

# Image preprocessing pipeline
transform = transforms.Compose([
    transforms.Resize((224, 224)),   # Resize for Vision Transformer
    transforms.ToTensor(),           # Convert PIL image to PyTorch tensor
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])