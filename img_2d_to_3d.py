import os
import torch
import cv2
import numpy as np

# --- 1. SETUP ---
input_folder = r"C:\Users\ASAD TECH\Downloads\AI\imagesdata"
output_folder = r"C:\Users\ASAD TECH\Downloads\AI\output_portrait"
if not os.path.exists(output_folder): os.makedirs(output_folder)

# --- 2. LOAD AI ---
midas = torch.hub.load("intel-isl/MiDaS", "MiDaS_small")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
midas.to(device).eval()
transform = torch.hub.load("intel-isl/MiDaS", "transforms").small_transform

print("🚀 Creating 3D Portrait Visuals (Original Colors, No Red Lines)...")

for filename in os.listdir(input_folder):
    if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
        # Load Original Image
        img = cv2.imread(os.path.join(input_folder, filename))
        h, w = img.shape[:2]

        # Generate Depth
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        input_batch = transform(img_rgb).to(device)
        with torch.no_grad():
            prediction = midas(input_batch)
            prediction = torch.nn.functional.interpolate(
                prediction.unsqueeze(1), size=(h, w), mode="bicubic", align_corners=False
            ).squeeze()
        
        # 0 = Background, 255 = Foreground
        depth_map = prediction.cpu().numpy()
        depth_norm = cv2.normalize(depth_map, None, 0, 255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U)

        # --- 3. APPLY 3D BLUR (The Visual) ---
        # Create a blurred version of the original image
        blurred_img = cv2.GaussianBlur(img, (21, 21), 0)

        # Use the 3D map as a mask: 
        # Where it's white (close), keep original. Where it's black (far), use blur.
        mask = depth_norm.astype(float) / 255.0
        mask = cv2.merge([mask, mask, mask]) # Make mask 3-channel

        # Combine: (Foreground * Mask) + (Background * (1 - Mask))
        out_img = (img * mask + blurred_img * (1.0 - mask)).astype(np.uint8)

        # Save result
        cv2.imwrite(os.path.join(output_folder, f"Portrait_{filename}"), out_img)
        print(f"✅ Created Portrait: {filename}")

print(f"\n🎉 Done! Clear 3D visuals are in: {output_folder}")