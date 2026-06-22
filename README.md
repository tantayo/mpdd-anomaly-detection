# Metal Plate Defect Detection (MPDD)

This project detects anomalies like rust and scratches on metal plates. It uses PatchCore (via Anomalib) to learn what a "normal" plate looks like, allowing it to flag anything that deviates from that baseline without needing labeled defect data during training.

## Project Layout

This codebase enforces a strict separation between settings, execution logic, and generated artifacts.

* configs/ - YAML files controlling all parameters (thresholds, batch sizes, paths). Modify these to change experiment behavior without touching Python code.
* data/ - Raw MPDD datasets (ignored by Git).
* runs/ - Unified output directory. Every execution creates a new timestamped folder here containing the model weights (.ckpt) and visual overlays from the test phase.
* src/ - Core logic, including dataset definitions and custom callbacks.
* tools/ - Execution scripts (train.py).

## Installation

PyTorch is intentionally decoupled from the requirements.txt file to ensure cross-platform compatibility. You must install the PyTorch version that matches your specific hardware.

1. Install PyTorch
(Example for Nvidia GPUs running CUDA 11.8):
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

(For CPU-only or Mac, refer to the official PyTorch installation guide.)

2. Install Pipeline Dependencies
Once PyTorch is installed, install the remaining packages:
    pip install -r requirements.txt

## Usage

### Train and Evaluate
The entire pipeline (feature extraction, memory bank building, and test set evaluation) is handled by a single execution script.
    python tools/train.py --config configs/train.yaml

What it does:
1. Fits the model: Extracts features and builds the Coreset memory bank using the training dataloader.
2. Evaluates the model: Automatically runs against the test dataset using the loaded weights.
3. Saves artifacts: Creates a new directory (e.g., runs/mpdd_2026-06-21_14-30/) containing your saved .ckpt file and the thresholded anomaly overlays generated during the test phase.

## Expected Output

### Performance Metrics
When the evaluation finishes, the engine will output the final metrics to the console. A healthy model should achieve an AUROC above 0.95.

    Testing ┏━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
            ┃        Test metric        ┃       DataLoader 0        ┃
            ┡━━━━━━━━━━━━━━━━━━━━━━━━━━━┇━━━━━━━━━━━━━━━━━━━━━━━━━━━┩
            │        image_AUROC        │          0.9850           │
            │         image_F1          │          0.9620           │
            └───────────────────────────┴───────────────────────────┘

### Visual Artifacts
The pipeline generates side-by-side overlays highlighting detected defects.

| Normal Plate Example | Defective Plate Example |
| :---: | :---: |
| ![Normal](assets/good.png) | ![Defective](assets/bad.png) |

## System Notes & Constraints

* **Dataset Source:** This pipeline is designed to work with the **Metal Parts Defect Detection (MPDD)** dataset. You can find the original data and citation information here: [MPDD Dataset Repository](https://github.com/stepanje/MPDD).
* Cleared Output Directories: The visualizer callback clears its target output directory upon initialization to prevent ghosting errors.
* Double Image Resizing: Images are forced to 512x512 in two places (dataloader and model pre-processor) to guarantee dimensional stability.
* Color Normalization: Test heatmaps must match standard ImageNet normalization (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]).
* Global Clamping: The visualizer uses global clamping to ensure heatmap intensity represents the same severity across all images in a run.