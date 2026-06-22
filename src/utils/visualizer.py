import torch
import os
import shutil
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
        raw_images = batch.image
        anomaly_map = outputs.anomaly_map

        norm_map = torch.clamp((anomaly_map - 2.0) / 10.0, 0, 1)
        clean_map = torch.where(norm_map > self.threshold, norm_map, torch.zeros_like(norm_map))

        for i in range(raw_images.shape[0]):
            img = raw_images[i].cpu()

            heatmap_rgb = torch.zeros_like(img)
            heatmap_rgb[0, :, :] = clean_map[i]  # Red channel

            side_by_side = torch.cat([img, heatmap_rgb], dim=2)

            final_img = F.to_pil_image(side_by_side.clamp(0, 1))
            final_img.save(os.path.join(self.save_dir, f"compare_batch_{batch_idx}_img_{i}.png"))