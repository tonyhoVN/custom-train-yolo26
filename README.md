# YOLOv26 Training Pipeline

This repo provides scripts to:
- convert run data into YOLO format
- train a YOLO model
- run inference on test images and save visual results

## 1. Environment Setup

Install Python dependencies:

```bash
pip install ultralytics opencv-python pyyaml
```

## 2. Download and Place Run Data

Put your raw runs inside `dataset/`.

Expected structure:

```text
dataset/
  run1/
    save_images/
    saved_transfer_results_duck/
      detections_transfer.json
    saved_transfer_results_spoon/
      detections_transfer.json
    ...
  run2/
    save_images/
    saved_transfer_results_baseball/
      detections_transfer.json
    ...
```

Notes:
- Each `runX` folder should contain `save_images/`.
- Each object folder should be named like `saved_transfer_results_<object_name>/`.
- Each object folder should include `detections_transfer.json` and mask files (for segmentation labels).

## 3. Create YOLO Dataset

Run data preparation:

```bash
python scripts/data_prepare.py --dataset-root dataset --output-root dataset/yolo --label-format segment 
```

This creates:

```text
dataset/yolo/
  train/images
  train/labels
  val/images
  val/labels
  test/images
  test/labels
  data.yaml
```

Default split ratio is `0.8 / 0.1 / 0.1` (train/val/test).

## 4. Configure Training

Edit training config file:

- `scripts/train_yolo.yaml`

Main fields:
- `data`: dataset yaml path (default `dataset/yolo/data.yaml`)
- `model`: base checkpoint (default `weight/yolo26n.pt`)
- `output_weight`: exported model path (default `weight/custom_model.pt`)
- `epochs`, `imgsz`, `batch`, `device`
- augmentation settings

Current augmentation setup is restricted to flip + lighting, with cut/zoom-style augmentations disabled.

## 5. Train Model

Run training with config:

```bash
python scripts/train_yolo.py
```

Outputs:
- run logs/checkpoints in `weight/runs/<name>/`
- final copied model at `weight/custom_model.pt`

## 6. Test / Inference on Test Images

Run inference on all images in `dataset/yolo/test/images`:

```bash
python scripts/test_yolo.py
```

Default behavior:
- loads `weight/custom_model.pt`
- saves visualized predictions to `runs/predict/custom_model_test`

Optional:

```bash
python scripts/test_yolo.py --save-txt
```

This also saves prediction label text files.
