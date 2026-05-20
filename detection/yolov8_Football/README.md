# Football/Soccer Object Detection using YOLOv8

## Overview
This project utilizes the **Ultralytics YOLOv8** framework for object detection, specifically trained to detect football-related entities (such as players or the ball) in images and videos. 

## Model
The project uses the Ultralytics YOLOv8 framework. Based on the provided weights (`yolo11s.pt` / `best.pt`), it utilizes a YOLO model architecture for fast and accurate object detection. 

## Installation
To run this project, you need to install the `ultralytics` package in addition to standard computer vision libraries (like OpenCV).

```bash
pip install ultralytics opencv-python torch torchvision
```

## Dataset
The dataset preparation scripts (`football_dataset.py`, `yolodataset.py`) suggest that the data is organized in a `dataset/football` folder containing MP4 clips and JSON annotation files. `yolodataset.py` converts these annotations into the standard YOLO format (txt files with normalized coordinates) into the `yolo8_dataset` directory.

## Usage

### Inference / Tracking
You can use the provided `test_yolo.py` script to run inference on videos (or images). The script loads the trained model weights and processes the input source.

```python
# test_yolo.py example
from ultralytics import YOLO

# Load the custom trained model
model = YOLO("output_kaggle/runs/detect/train/weights/best.pt")

# Run prediction on a video
print("Scanning video...")
results_vid = model.predict(
    source="test.mp4",
    save=True,  # Save the annotated video
    show=True,  # Display the video while processing
    conf=0.5    # Confidence threshold
)
print("Complete! Check the runs/detect/predict folder for results.")
```

**To run the script via CLI:**
```bash
python test_yolo.py
```
*Note: Ensure you have `test.mp4` in your directory or update the source path in the script.*

Alternatively, you can run YOLO directly from the command line if you have the `ultralytics` package installed:
```bash
yolo task=detect mode=predict model=output_kaggle/runs/detect/train/weights/best.pt source=test.mp4 conf=0.5 show=True
```

*[Insert a sample frame from the output video showing tracked players/ball here]*
