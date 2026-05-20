import torch
import torch.nn as nn
import numpy as np
import cv2
import os
import argparse
from Animal import Animal_Dataset as AnimalDataset
from torchvision.models import resnet18, ResNet18_Weights, mobilenet_v2, MobileNet_V2_Weights

def get_args():
    parser = argparse.ArgumentParser(description="Test CNN model")
    parser.add_argument("--data_path", "-d", type=str, default="animals", help="path to the root of dataset")
    parser.add_argument("--image_path", "-a", type=str, required=True)
    parser.add_argument("--image_size", "-i", type=int, default=224)
    parser.add_argument("--checkpoint", "-p", type=str, default="trained_models/best.pt")
    args = parser.parse_args()
    return args


def inference(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT)
    model.classifier[1] = nn.Linear(in_features=1280, out_features=10, bias=True)
    model.to(device)
    if args.checkpoint is not None and os.path.isfile(args.checkpoint):
        checkpoint = torch.load(args.checkpoint)
        model.load_state_dict(checkpoint["model_params"])
    else:
        print("No checkpoint provided")
        exit(0)
    model.eval()
    dataset = AnimalDataset(args.data_path, True, None)
    categories = dataset.categories
    # print(categories)
    ori_image = cv2.imread(args.image_path)
    image = cv2.cvtColor(ori_image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (args.image_size, args.image_size))
    image = np.transpose(image, (2, 0, 1))/255.
    image = torch.from_numpy(image).float()
    image = image[None, :, :, :]
    image = image.to(device)
    model.eval()
    softmax = nn.Softmax()
    with torch.no_grad():
        prediction = model(image)
        prediction = softmax(prediction)
        conf_score, predicted_class = torch.max(prediction, dim=1)
    print(categories)
    cv2.imshow("{} with score of {:.4f}".format(categories[predicted_class], conf_score.item()), ori_image)
    cv2.waitKey(0)
    return


if __name__ == '__main__':
    args = get_args()
    inference(args)