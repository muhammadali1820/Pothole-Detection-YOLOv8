# Pothole Detection with YOLOv8

Single-class object detection of road potholes with YOLOv8, comparing a YOLOv8n baseline with two controlled changes: larger input size with longer training, and a larger model (YOLOv8s).

**Author:** Muhammad Ali · [GitHub](https://github.com/muhammadali1820) · [LinkedIn](https://linkedin.com/in/muhammad-ali-software)

## Results (validation split)

| Run | Model | Input | Epochs | mAP@50 | Precision | Recall | mAP@50-95 |
|---|---|---|---|---|---|---|---|
| Baseline | YOLOv8n (3.0 M params) | 640 | 20 | 73.9% | 76.4% | 64.8% | 42.3% |
| Experiment 1 | YOLOv8n (3.0 M params) | 832 | 50 | 76.9% | 77.1% | 69.4% | 45.5% |
| Experiment 2 | YOLOv8s (11.1 M params) | 832 | 50 | **78.3%** | 76.3% | 71.5% | 45.8% |

- Larger inputs and longer training gave +3.0 points mAP@50 over the baseline; moving from YOLOv8n to YOLOv8s added another +1.4 points.
- Inference on a Tesla T4: about 1.7 ms per image for YOLOv8n at 640 px and 7.2 ms for YOLOv8s at 832 px (Ultralytics timing, excluding pre- and post-processing), so both models run in real time.

**Important:** these numbers are measured on the **validation** split (555 images, 1,449 potholes), which was also used to select the best epoch and the best experiment, so they are likely slightly optimistic. Evaluation on the held-out test split (277 images) is listed below as pending work.

## Dataset

- Source: Roboflow Universe project `pothole-jujbl-ltabz`, version 1, licence CC BY 4.0
- Split as provided: **1,939 train / 555 validation / 277 test** images (2,771 total), 1 class (`Pothole`)
- Labels in YOLO format; 10 background images in train and 4 in validation

## Training setup

- Ultralytics 8.4.14, PyTorch 2.9, Google Colab Tesla T4
- Optimizer selected automatically by Ultralytics: AdamW (lr 0.002, momentum 0.9)
- Batch size 16 (baseline), 12 (Experiment 1), 8 (Experiment 2); early-stopping patience 20 for the 50-epoch runs
- Default Ultralytics augmentations; no other hyperparameters were changed

Experiment 1 changed two settings at once (input size and epochs), so their individual effects cannot be separated.

## Repository contents

| File | Description |
|---|---|
| `pothole_detection_yolov8.ipynb` | Full training and evaluation notebook with outputs |
| `best.pt` | Weights of Experiment 1 (YOLOv8n, 832 px) |

Add your Roboflow API key in Colab **Secrets** as `ROBOFLOW_API_KEY` before running the notebook.

## Usage

```bash
pip install ultralytics
```

```python
from ultralytics import YOLO

model = YOLO("best.pt")
results = model.predict("road.jpg", imgsz=832, conf=0.25)
results[0].show()
```

## Limitations and next steps

- Report metrics on the held-out **test split** (`model.val(split="test")`).
- Many images are frames from the same road videos (`sceneXX-YY` file names). If frames of one scene appear in more than one split, validation and test scores are optimistic; a scene-level split would give a fairer estimate.
- Single dataset and a single training run per configuration (no repeated seeds).
- Add per-image error analysis (missed small or water-filled potholes, false positives on patches and shadows).
