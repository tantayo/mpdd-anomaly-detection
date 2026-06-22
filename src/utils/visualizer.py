import torch
import os
import shutil
import cv2
import numpy as np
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

        mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=device).view(3, 1, 1)

        raw_images = (batch.image * std) + mean
        raw_images = raw_images.clamp(0, 1)

        anomaly_map = outputs.anomaly_map.to(device)

        norm_map = torch.clamp((anomaly_map - 2.0) / 10.0, 0, 1)

        for i in range(raw_images.shape[0]):
            img = raw_images[i]  # [3, H, W] in RGB

            heatmap = norm_map[i].squeeze()  # [H, W]

            heatmap = torch.where(heatmap > self.threshold, heatmap, torch.zeros_like(heatmap))

            heatmap_np = (heatmap.cpu().numpy() * 255).astype(np.uint8)
            heatmap_color = cv2.applyColorMap(heatmap_np, cv2.COLORMAP_JET)
            heatmap_rgb = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
            heatmap_tensor = torch.from_numpy(heatmap_rgb).permute(2, 0, 1).float() / 255.0

            img_np = (img.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)

            side_by_side = np.concatenate([img_np, heatmap_rgb], axis=1)

            save_path = os.path.join(self.save_dir, f"compare_batch_{batch_idx}_img_{i}.png")
            cv2.imwrite(save_path, cv2.cvtColor(side_by_side, cv2.COLOR_RGB2BGR))
