import torch
import os
import shutil
import cv2
import numpy as np
import torchvision.transforms.functional as F
from lightning.pytorch.callbacks import Callback


class ThresholdedVisualizer(Callback):
    def __init__(self, threshold=0.7, save_dir="clean_viz"):
        self.threshold = threshold
        self.save_dir = save_dir
        if os.path.exists(self.save_dir):
            shutil.rmtree(self.save_dir)
        os.makedirs(save_dir, exist_ok=True)

    def on_test_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        device = batch.image.device

        # Move mean/std to the same device as the batch
        mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=device).view(3, 1, 1)

        # Now the math will work because both are on cuda:0
        raw_images = (batch.image * std) + mean
        raw_images = raw_images.clamp(0, 1)

        anomaly_map = outputs.anomaly_map.to(device)  # Ensure map is also on device

        # 2. Process heatmap
        norm_map = torch.clamp((anomaly_map - 2.0) / 10.0, 0, 1)

        for i in range(raw_images.shape[0]):
            img = raw_images[i]  # [3, H, W] in RGB

            # Create a heatmap
            heatmap = norm_map[i].squeeze()  # [H, W]

            # Apply threshold
            heatmap = torch.where(heatmap > self.threshold, heatmap, torch.zeros_like(heatmap))

            # 3. Convert to RGB visualization
            # Instead of just Red, let's create a real heatmap
            heatmap_np = (heatmap.cpu().numpy() * 255).astype(np.uint8)
            heatmap_color = cv2.applyColorMap(heatmap_np, cv2.COLORMAP_JET)
            heatmap_rgb = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
            heatmap_tensor = torch.from_numpy(heatmap_rgb).permute(2, 0, 1).float() / 255.0

            # 4. Blend and Concatenate
            img_np = (img.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)

            # Create side-by-side
            # To get a high-quality side-by-side, concatenate in numpy
            side_by_side = np.concatenate([img_np, heatmap_rgb], axis=1)

            # Save directly using OpenCV for speed and color accuracy
            save_path = os.path.join(self.save_dir, f"compare_batch_{batch_idx}_img_{i}.png")
            cv2.imwrite(save_path, cv2.cvtColor(side_by_side, cv2.COLOR_RGB2BGR))

    # def on_test_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
    #     raw_images = batch.image
    #     anomaly_map = outputs.anomaly_map
    #
    #     norm_map = torch.clamp((anomaly_map - 2.0) / 10.0, 0, 1)
    #     clean_map = torch.where(norm_map > self.threshold, norm_map, torch.zeros_like(norm_map))
    #
    #     for i in range(raw_images.shape[0]):
    #         img = raw_images[i].cpu()
    #
    #         heatmap_rgb = torch.zeros_like(img)
    #         heatmap_rgb[0, :, :] = clean_map[i]  # Red channel
    #
    #         side_by_side = torch.cat([img, heatmap_rgb], dim=2)
    #
    #         final_img = F.to_pil_image(side_by_side.clamp(0, 1))
    #         final_img.save(os.path.join(self.save_dir, f"compare_batch_{batch_idx}_img_{i}.png"))