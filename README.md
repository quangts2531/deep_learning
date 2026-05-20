# Deep Learning Projects Collection

This repository contains a collection of Computer Vision projects focusing on Image Classification and Object Detection tasks. It includes implementations of popular deep learning models and architectures using PyTorch and Ultralytics YOLO.

## Directory Structure

```
deepLearning/
├── classification/
│   └── Animal/                 # Image classification using MobileNetV2
├── detection/
│   ├── fasterrcnn_resnet50_VOC12/ # Object detection using Faster R-CNN (ResNet50)
│   └── yolov8_Football/           # Object detection using YOLOv8
```

## General Prerequisites

To run the projects in this repository, you will generally need the following libraries:
- Python 3.8+
- PyTorch
- Torchvision
- OpenCV (cv2)
- Numpy
- Matplotlib
- Ultralytics (for YOLO projects)

## Setup and Installation

1. **Clone the repository:**
   ```bash
   git clone <repository_url>
   cd deepLearning
   ```

2. **Create a virtual environment (recommended):**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows, use `.venv\Scripts\activate`
   ```

3. **Install general dependencies:**
   Each project may have its own specific requirements, but you can install the common ones:
   ```bash
   pip install torch torchvision torchaudio opencv-python numpy matplotlib tqdm scikit-learn
   ```
   *Note: For the YOLO project, you will also need to install the `ultralytics` package.*

Please refer to the `README.md` in each sub-project directory for specific details on datasets, training, and inference.
