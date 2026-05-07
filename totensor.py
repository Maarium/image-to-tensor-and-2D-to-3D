import os
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import matplotlib.pyplot as plt

# ==============================
# DATASET CLASS
# ==============================
class ImageDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform

        self.image_paths = [
            os.path.join(root_dir, f)
            for f in os.listdir(root_dir)
            if f.lower().endswith((".png", ".jpg", ".jpeg"))
        ]

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        path = self.image_paths[idx]

        # Convert image to GRAYSCALE
        image = Image.open(path).convert("L")

        # Apply transforms
        if self.transform:
            image = self.transform(image)

        # Remove channel dimension
        # [1,128,128] -> [128,128]
        image = image.squeeze(0)

        return image, path


# ==============================
# TRANSFORMS
# ==============================
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])


# ==============================
# LOAD DATASET
# ==============================
dataset = ImageDataset(
    root_dir="C:/Users/ASAD TECH/Downloads/AI/imagesdata",
    transform=transform
)

loader = DataLoader(
    dataset,
    batch_size=5,
    shuffle=False
)


# ==============================
# STORE ALL TENSORS
# ==============================
all_images = []
all_paths = []

for images, paths in loader:
    print("Batch shape:", images.shape)

    all_images.append(images)
    all_paths.extend(paths)

# Merge all batches
all_images = torch.cat(all_images, dim=0)

print("\nFinal Tensor Shape:", all_images.shape)


# ==============================
# SAVE TENSORS
# ==============================
torch.save(all_images, "output_2d_tensors.pt")

print("\nTensors saved successfully!")


# ==============================
# LOAD SAVED TENSORS
# ==============================
loaded = torch.load("output_2d_tensors.pt")

print("\nLoaded Tensor Shape:", loaded.shape)


# ==============================
# DISPLAY IMAGES
# ==============================
def show_images(tensor_batch, n=5):
    plt.figure(figsize=(10, 5))

    for i in range(n):
        img = tensor_batch[i]

        plt.subplot(1, n, i + 1)
        plt.imshow(img, cmap="gray")
        plt.axis("off")

    plt.show()


# Show first 5 images
show_images(loaded, n=5)