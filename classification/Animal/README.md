# Animal Image Classification

## Overview
This project implements an image classification model to categorize different species of animals. It provides scripts for both training the model on a dataset and performing inference on new images.

## Dataset
The project expects a dataset structured with `train` and `test` directories, where each subdirectory corresponds to an animal category (class). By default, it looks for a directory named `animals` in the root of this project.

```
animals/
├── train/
│   ├── category_1/
│   ├── category_2/
│   └── ...
└── test/
    ├── category_1/
    ├── category_2/
    └── ...
```
*[Insert a link or instructions on where to download the dataset if applicable]*

## Model Architecture
The default model used is a pre-trained **MobileNetV2** from `torchvision.models`. The classifier head has been modified to output predictions for 10 classes (this can be adjusted in the code based on your dataset). The project also includes definitions for custom architectures like `SimpleCNN` and `AdvancedCNN` in `modeling.py`.

## How to Run

### Training
To train the model, run the `train_model.py` script. You can specify various hyperparameters using command-line arguments.

```bash
python train_model.py \
    --data_path animals \
    --num_epochs 100 \
    --batch_size 16 \
    --image_size 224 \
    --lr 0.001 \
    --checkpoint_dir trained_models \
    --tensorboard_dir tensorboard
```

- `--data_path` or `-d`: Path to the root of the dataset (default: `animals`).
- `--num_epochs` or `-n`: Number of training epochs (default: `100`).
- `--batch_size` or `-b`: Batch size for training and validation (default: `16`).
- `--image_size` or `-i`: Image size to resize inputs to (default: `224`).
- `--lr` or `-l`: Learning rate for the SGD optimizer (default: `0.001`).
- `--checkpoint_dir` or `-c`: Directory to save model checkpoints (default: `trained_models`).
- `--tensorboard_dir` or `-t`: Directory for TensorBoard logs (default: `tensorboard`).

### Inference / Testing
To test the trained model on a single image, use the `inference.py` script.

```bash
python inference.py \
    --image_path path/to/your/image.jpg \
    --data_path animals \
    --image_size 224 \
    --checkpoint trained_models/best.pt
```

- `--image_path` or `-a`: (Required) Path to the image you want to classify.
- `--checkpoint` or `-p`: Path to the trained model checkpoint (default: `trained_models/best.pt`).

The script will display the image along with the predicted class and confidence score.

*[Insert sample output image here]*
