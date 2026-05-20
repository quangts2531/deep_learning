import os
import argparse

import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt

from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights
import torch.nn as nn


def get_args():
    parser = argparse.ArgumentParser(description="Train CNN model")
    parser.add_argument("--image_path", "-b", type=str, default="download.jpeg")
    parser.add_argument("--checkpoint_path", "-c", type=str, default="trained_models/best.pt")

    args = parser.parse_args()
    return args


def runing(args):
    classes = ["background", "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair",
               "cow", "diningtable", "dog", "horse", "motorbike", "person", "pottedplant", "sheep", "sofa",
               "train", "tvmonitor"
               ]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor.cls_score = nn.Linear(in_features, len(classes))
    model.roi_heads.box_predictor.bbox_pred = nn.Linear(in_features, len(classes) * 4)
    model.to(device)


    if args.checkpoint_path is not None and os.path.isfile(args.checkpoint_path):
        checkpoint = torch.load(args.checkpoint_path)
        model.load_state_dict(checkpoint["model_params"])
    else:
        print("No checkpoint provided")
        exit(0)


    model.eval()

    image = cv2.imread(args.image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)/255
    images = torch.from_numpy(np.transpose(image, (2, 0, 1))).float().to(device)

    with torch.no_grad():
        predicts = model([images])[0]

    for bbox, label, score in zip(predicts["boxes"], predicts["labels"], predicts["scores"]):
        if score > 0.7:
            x_min, y_min, x_max, y_max = bbox.int().tolist()
            cv2.rectangle(image, (x_min, y_min), (x_max, y_max), (0, 0, 255), 2)
            cv2.putText(image, f"""{classes[label]} {score:.2f}""", (x_min, y_min), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (36, 255, 12), 2)

    cv2.imwrite('result.jpg', image)

    plt.imshow(image)
    plt.title('Matplotlib')
    plt.show()


if __name__ == "__main__":
    args = get_args()
    runing(args)


