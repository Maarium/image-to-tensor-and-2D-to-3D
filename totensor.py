import os
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import matplotlib.pyplot as plt

# 🧠 Dataset (no labels needed)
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
        image = Image.open(path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, path


# 🔄 Transform
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])

# 📂 Load dataset
dataset = ImageDataset(
    root_dir="C:/Users/ASAD TECH/Downloads/AI/imagesdata",
    transform=transform
)

loader = DataLoader(dataset, batch_size=5, shuffle=False)

# 💾 Store all tensors
all_images = []
all_paths = []

for images, paths in loader:
    all_images.append(images)
    all_paths.extend(paths)

# Merge batches
all_images = torch.cat(all_images, dim=0)

# 💾 SAVE OUTPUT
torch.save(all_images, "output_tensors.pt")
print("Saved tensor shape:", all_images.shape)

# 🔍 LOAD ONE SAMPLE BACK (optional)
loaded = torch.load("output_tensors.pt")
print("Loaded shape:", loaded.shape)


# 🖼️ DISPLAY IMAGES
def show_images(tensor_batch, n=5):
    plt.figure(figsize=(10,5))

    for i in range(n):
        img = tensor_batch[i].permute(1, 2, 0)  # CHW → HWC
        plt.subplot(1, n, i + 1)
        plt.imshow(img)
        plt.axis("off")

    plt.show()


show_images(loaded, n=5)