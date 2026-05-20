# Object Detection with Faster R-CNN (ResNet50) on PASCAL VOC 2012

## Overview
This project implements an object detection pipeline using a PyTorch/Torchvision **Faster R-CNN** model with a **ResNet50-FPN** backbone. The model is configured to be fine-tuned or trained on the **PASCAL VOC 2012** dataset, detecting 20 different object classes.

## Dataset Preparation
The project uses the PASCAL VOC 2012 dataset. The dataset loading logic is handled in `VOCDataset.py`.

By default, the code expects the dataset to be located in the `data/` directory.

*[Insert instructions on how to download the VOC 2012 dataset if not automatically handled, or provide a link to the official source]*

## Training
To train the Faster R-CNN model, run the `Training.py` script. It uses SGD optimizer and logs metrics (Loss, mAP) to TensorBoard.

```bash
python Training.py \
    --data_path data \
    --batch_size 1 \
    --lr 0.001 \
    --num_epochs 50 \
    --save_path trained_models \
    --log_path tensorboard
```

- `--data_path` or `-d`: Path to the root of the dataset (default: `data`).
- `--batch_size` or `-b`: Batch size (default: `1`).
- `--lr` or `-l`: Learning rate (default: `0.001`).
- `--num_epochs` or `-n`: Number of epochs to train (default: `50`).
- `--save_path` or `-c`: Directory to save model checkpoints (default: `trained_models`).
- `--log_path` or `-t`: Directory for TensorBoard logs (default: `tensorboard`).

### Metrics
The training process calculates Mean Average Precision (mAP) during the validation phase and saves the model with the best mAP as `best.pt`.

*[Insert metric graphs like mAP or Loss from TensorBoard here]*

## Inference
To run object detection on a new image using the trained model, use the `inference.py` script.

```bash
python inference.py \
    --image_path path/to/your/image.jpg \
    --checkpoint_path trained_models/best.pt
```

- `--image_path` or `-b`: Path to the input image (default: `download.jpeg`).
- `--checkpoint_path` or `-c`: Path to the trained checkpoint (default: `trained_models/best.pt`).

The script will process the image, draw bounding boxes around detected objects with a confidence score > 0.7, save the result as `result.jpg`, and display it using Matplotlib.

*[Insert a sample input/output image showing bounding boxes here]*
