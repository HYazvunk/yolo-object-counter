# YOLO Object Counter

Real-time vehicle and pedestrian counting using YOLOv8 and ByteTrack.

## Overview

Two independent tracking scripts that detect and count objects crossing a virtual line in a video feed.

| Script | Task |
|---|---|
| `main_car.py` | Counts vehicles (car, truck, bus, motorcycle, bicycle) crossing a diagonal line |
| `main_people.py` | Counts pedestrians moving left or right across a vertical center line |

## How It Works

Both scripts use **YOLOv8n** for detection and **ByteTrack** for multi-object tracking. A virtual counting line is drawn on the frame; when a tracked object's center crosses from one side of the line to the other, the counter increments. Each object is counted only once using its unique track ID.

## Requirements

- Python 3.10+
- Dependencies listed in `requirements.txt`

```bash
pip install -r requirements.txt
```

## Usage

**Vehicle counting** — place `IMG_5268.MOV` in the project folder, then run:
```bash
python main_car.py
```

**Pedestrian direction tracking** — place `2.mp4` in the project folder, then run:
```bash
python main_people.py
```

Press `Q` to quit either script.

## Datasets

- Vehicle video: [Kaggle – Car Detection Videos](https://www.kaggle.com/datasets/benjaminguerrieri/car-detection-videos)
- Crowd video: [Kaggle – CrowdUIT](https://www.kaggle.com/datasets/khitthanhnguynphan/crowduit)

## Model

YOLOv8n weights (`yolov8n.pt`) are downloaded automatically by Ultralytics on first run.
