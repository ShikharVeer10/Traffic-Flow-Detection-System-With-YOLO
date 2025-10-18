# Traffic Flow Detection System

Real-time traffic flow detection and congestion estimation using YOLO and OpenCV. Supports image, video, webcam, and screen capture inputs with vehicle tracking, counting, and regional density heatmaps.

## Features

- **Traffic Congestion Classification**: Automatic LOW/MODERATE/HIGH congestion labeling
- **Vehicle Detection & Tracking**: YOLO-based detection with simple centroid tracker
- **Regional Density Heatmap**: 4x4 grid overlay showing high-density areas
- **Multi-Source Input**: Image, video, webcam, or screen region capture
- **Counting Line**: Vehicle crossing counter with configurable line position
- **Flexible Modes**: Model-based (accurate) or heuristic fallback (no model required)
- **Segmentation Support**: Segmentation visualization for crosswalk/lane detection
- **Training Helper**: CSV-to-YOLO dataset converter and training pipeline

## Quick Start

### Prerequisites

```powershell
# Navigate to project folder
cd TrafficFlowDetection

# Create virtual environment (recommended)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install opencv-python
pip install ultralytics  # optional, for YOLO model inference
pip install mss          # optional, for screen capture
```

### Basic Usage

1. **Single Image Detection** (no model, fast):
```powershell
python Detection.py --image "images\sample.jpg" --out "detection_output.jpg" --no-model
```

2. **Traffic Flow with Heatmap** (bounding boxes + regional density):
```powershell
python traffic_flow.py --source "images\sample.jpg" --out "tf_output.jpg" --no-model
```

3. **With YOLO Model** (accurate detection):
```powershell
python traffic_flow.py --model "models\your_model.pt" --source "images\sample.jpg" --out "tf_output.jpg"
```

4. **Live Webcam**:
```powershell
python traffic_flow.py --model "models\your_model.pt" --source camera
```

5. **Screen Capture** (requires `mss`):
```powershell
python traffic_flow.py --source screen --top 0 --left 0 --width 1280 --height 720
```

## Project Structure

```
TrafficFlowDetection/
├── Detection.py              # Single-image congestion classifier
├── traffic_flow.py           # Main detection + tracking + heatmap
├── Segmenter.py              # Segmentation visualization
├── Crosswalk_seg_det.py      # Screen capture demo
├── train_from_csv.py         # CSV → YOLO dataset helper
├── requirements.txt          # Dependencies
├── README.md                 # This file
└── .gitignore                # Git ignore rules
```

## Scripts Overview

### `Detection.py`
Quick single-image traffic congestion detection with traffic-light indicator.

**CLI Example**:
```powershell
python Detection.py --image "images\sample.jpg" --out "output.jpg" --no-model
```

### `traffic_flow.py`
Full detection, tracking, counting, and heatmap visualization.

**CLI Example**:
```powershell
python traffic_flow.py --model "models\yolo.pt" --source "video.mp4" --out "annotated.mp4"
```

**Key Options**:
- `--model`: YOLO model path
- `--source`: `image.jpg`, `video.mp4`, `camera`, or `screen`
- `--out`: Output file path
- `--conf`: Detection confidence (default: 0.25)
- `--line x1 y1 x2 y2`: Custom counting line
- `--vehicle-only`: Filter to vehicle classes
- `--no-model`: Use heuristic mode

### `train_from_csv.py`
Convert CSV annotations to YOLO dataset and train.

**CLI Example**:
```powershell
python train_from_csv.py --csv "annotations.csv" --images-root "images" --out-dir "yolo_dataset" --train
```

## Congestion Thresholds

- **HIGH**: `vehicle_count >= 20` OR `coverage > 0.25`
- **MODERATE**: `vehicle_count >= 8` OR `coverage > 0.08`
- **LOW**: Otherwise

Adjust in `estimate_congestion()` function as needed.

## Outputs

- **detection_output.jpg**: Traffic-light signal + congestion label
- **tf_output.jpg**: Boxes, IDs, counts, label, and 4x4 heatmap overlay

## Troubleshooting

- **No GUI**: Scripts auto-save images. Always use `--out`.
- **Missing ultralytics**: Install with `pip install ultralytics` or use `--no-model`.
- **Low accuracy**: Use trained YOLO model instead of heuristic.

## License

MIT License

## Contributing

Contributions welcome! Open an issue or PR.

---

**Note**: YOLO model files (`.pt`) not included. Provide your own or use `--no-model` for demo.
