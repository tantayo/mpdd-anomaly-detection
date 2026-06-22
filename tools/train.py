import os
import yaml
import argparse
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from anomalib.models import Patchcore
from anomalib.engine import Engine
from anomalib.data.dataclasses.torch import ImageBatch
import albumentations as A
from albumentations.pytorch import ToTensorV2
from anomalib.pre_processing import PreProcessor
from torchvision.transforms import v2

from src.data.dataset import MPDDMetalPlateDataset
from src.utils.visualizer import ThresholdedVisualizer


def load_config(config_path):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def setup_infrastructure(config, project_root):
    """Isolates all the directory and timestamp logic."""
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_name = f"{config['project']['name']}_{timestamp}"
    run_dir = project_root / "runs" / run_name
    overlays_dir = run_dir / "overlays"

    os.makedirs(overlays_dir, exist_ok=True)
    return run_dir, overlays_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/train.yaml", help="Path to config file")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    config = load_config(args.config)

    run_dir, overlays_dir = setup_infrastructure(config, project_root)
    print(f"--- Starting Run: {run_dir.name} ---")

    data_dir = project_root / config["project"]["data_dir"]
    input_size = config["model"]["input_size"]

    train_transforms = A.Compose([
        A.Resize(input_size, input_size),
        A.SafeRotate(limit=10, p=0.2),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])

    test_transforms = A.Compose([
        A.Resize(input_size, input_size),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ])

    train_dataset = MPDDMetalPlateDataset(base_dir=data_dir, split="train", transform=train_transforms)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config["trainer"]["batch_size"],
        shuffle=True,
        num_workers=config["trainer"]["num_workers"],
        collate_fn=ImageBatch.collate
    )

    test_dataset = MPDDMetalPlateDataset(base_dir=data_dir, split="test", transform=test_transforms)
    test_loader = DataLoader(
        test_dataset,
        batch_size=config["trainer"]["batch_size"],
        shuffle=False,
        collate_fn=ImageBatch.collate
    )

    transform = v2.Compose([v2.Resize(size=(input_size, input_size))])
    pre_processor = PreProcessor(transform=transform)

    model = Patchcore(
        backbone=config["model"]["backbone"],
        layers=["layer2", "layer3"],
        coreset_sampling_ratio=config["model"]["coreset_sampling_ratio"],
        pre_processor=pre_processor
    )

    engine = Engine(
        default_root_dir=str(run_dir),
        max_epochs=config["trainer"]["max_epochs"],
        devices=1,
        accelerator="auto",
        callbacks=[
            ThresholdedVisualizer(
                threshold=config["visualizer"]["threshold"],
                save_dir=str(overlays_dir)
            )
        ]
    )

    engine.fit(model=model, train_dataloaders=train_loader)
    engine.test(model=model, dataloaders=test_loader)


if __name__ == "__main__":
    main()

















# import torch
# from pathlib import Path
# from torch.utils.data import DataLoader
# from anomalib.models import Patchcore
# from anomalib.engine import Engine
# import albumentations as A
# from albumentations.pytorch import ToTensorV2
# from anomalib.data.dataclasses.torch import ImageBatch
#
# from anomalib.pre_processing import PreProcessor
# from torchvision.transforms import v2
#
# from src.data.dataset import MPDDMetalPlateDataset
# from src.utils.visualizer import ThresholdedVisualizer
#
# transform = v2.Compose([
#     v2.Resize(size=(512, 512)),
# ])
# pre_processor = PreProcessor(transform=transform)
#
# def main():
#     train_transforms = A.Compose([
#         A.Resize(512, 512),
#         A.SafeRotate(limit=10, p=0.2),
#         # A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.2),
#         # A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
#         A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
#         ToTensorV2()
#     ])
#
#     test_transforms = A.Compose([
#         A.Resize(512, 512),
#         A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
#         A.pytorch.ToTensorV2()
#     ])
#
#     script_dir = Path(__file__).resolve().parent
#     project_root = script_dir.parent
#     data_dir = project_root / "data/mpdd/metal_plate/"
#     output_dir = project_root / "output/"
#
#     train_dataset = MPDDMetalPlateDataset(base_dir=data_dir, split="train", transform=train_transforms)
#     train_loader = DataLoader(train_dataset,
#                               batch_size=8,
#                               shuffle=True,
#                               num_workers=4,
#                               collate_fn=ImageBatch.collate)
#     test_dataset = MPDDMetalPlateDataset(base_dir=data_dir, split="test", transform=test_transforms)
#     test_loader = DataLoader(test_dataset,
#                              batch_size=8,
#                              shuffle=False,
#                              collate_fn=ImageBatch.collate)
#
#     model = Patchcore(
#         backbone="resnet18",
#         layers=["layer2", "layer3"],
#         coreset_sampling_ratio=0.05,
#         pre_processor=pre_processor
#     )
#
#     engine = Engine(
#         max_epochs=1,
#         devices=1,
#         accelerator="auto",
#         callbacks=[ThresholdedVisualizer(threshold=0.9, save_dir=output_dir)]
#     )
#
#     print("Extracting features and building the memory bank...")
#     engine.fit(model=model, train_dataloaders=train_loader)
#     print("Calibration complete!")
#
#     print("Evaluating against the test set...")
#     test_results = engine.test(model=model, dataloaders=test_loader)
#
# if __name__ == "__main__":
#     main()