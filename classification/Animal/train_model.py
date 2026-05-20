import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from Animal import Animal_Dataset
from modeling import AdvancedCNN
from torchvision.transforms import Compose, ToTensor, Resize
from torch.utils.data import DataLoader
import sys

from sklearn.metrics import accuracy_score, confusion_matrix
import numpy as np
import os
import argparse
from tqdm.autonotebook import tqdm
import matplotlib.pyplot as plt
from torchvision.models import resnet18, ResNet18_Weights, mobilenet_v2, MobileNet_V2_Weights

def get_args():
    parser = argparse.ArgumentParser(description="Train CNN model")
    parser.add_argument("--data_path", "-d", type=str, default="animals", help="path to the root of dataset")
    parser.add_argument("--num_epochs", "-n", type=int, default=100)
    parser.add_argument("--batch_size", "-b", type=int, default=16)
    parser.add_argument("--image_size", "-i", type=int, default=224)
    parser.add_argument("--lr", "-l", type=float, default=0.001)
    parser.add_argument("--checkpoint_dir", "-c", type=str, default="trained_models")
    parser.add_argument("--checkpoint", "-p", type=str, default=None)
    parser.add_argument("--tensorboard_dir", "-t", type=str, default="tensorboard")

    args = parser.parse_args()
    return args

def plot_confusion_matrix(writer, cm, class_names, epoch):
    """
    Returns a matplotlib figure containing the plotted confusion matrix.

    Args:
       cm (array, shape = [n, n]): a confusion matrix of integer classes
       class_names (array, shape = [n]): String names of the integer classes
    """


    figure = plt.figure(figsize=(20, 20))
    # color map: https://matplotlib.org/stable/gallery/color/colormap_reference.html
    plt.imshow(cm, interpolation='nearest', cmap="plasma")
    plt.title("Confusion matrix")
    plt.colorbar()
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45)
    plt.yticks(tick_marks, class_names)

    # Normalize the confusion matrix.
    cm = np.around(cm.astype('float') / cm.sum(axis=1)[:, np.newaxis], decimals=2)

    # Use white text if squares are dark; otherwise black.
    threshold = cm.max() / 2.

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > threshold else "black"
            plt.text(j, i, cm[i, j], horizontalalignment="center", color=color)

    plt.tight_layout()
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    writer.add_figure('confusion_matrix', figure, epoch)

def train(args):

    if not os.path.isdir(args.checkpoint_dir):
        os.makedirs(args.checkpoint_dir)

    if not os.path.isdir(args.tensorboard_dir):
        os.makedirs(args.tensorboard_dir)
    writer = SummaryWriter(args.tensorboard_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transform = Compose([
        ToTensor(),
        Resize((args.image_size, args.image_size), antialias=True)
    ])
    train_dataset = Animal_Dataset(args.data_path, True, transform)
    train_dataloader = DataLoader(
        dataset=train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=0
    )
    val_dataset = Animal_Dataset(args.data_path, False, transform)
    val_dataloader = DataLoader(
        dataset=val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0
    )
    # model = AdvancedCNN(len(train_dataset.categories))
    model = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT)
    model.classifier[1] = nn.Linear(in_features=1280, out_features=10, bias=True)
    optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9)
    if args.checkpoint is not None and os.path.isfile(args.checkpoint):
        checkpoint = torch.load(args.checkpoint)
        start_epoch = checkpoint["epoch"]
        best_acc = checkpoint["best_acc"]
        model.load_state_dict(checkpoint["model_params"])
        # optimizer.load_state_dict(checkpoint["optimizer"])
    else:
        best_acc = -1
        start_epoch = 0

    model.to(device)
    num_iters = len(train_dataloader)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(start_epoch, args.num_epochs):
        # Train:
        model.train()
        progress_bar = tqdm(train_dataloader, colour="cyan")
        all_losses = []
        for iter, (images, labels) in enumerate(progress_bar):
            images = images.to(device)
            labels = labels.to(device)
            # Forward
            output = model(images)

            loss = criterion(output, labels)
            all_losses.append(loss.item())
            loss_value = np.mean(all_losses)
            progress_bar.set_description("Epoch: {}/{}. Loss: {:0.4f}".format(epoch + 1, args.num_epochs, loss_value))
            writer.add_scalar('Train/Loss', loss_value, epoch*num_iters+iter)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # Validation
        model.eval()
        all_labels = []
        all_predictions = []
        all_losses = []
        with torch.no_grad():
        # with torch.inference_mode():  # From Pytorch 1.9
            for iter, (images, labels) in enumerate(val_dataloader):
                images = images.to(device)
                labels = labels.to(device)
                # Forward
                output = model(images)    # output's shape: [B, num_classes]
                loss = criterion(output, labels)
                all_losses.append(loss.item())
                predictions = torch.argmax(output, dim=1)
                all_labels.extend(labels.tolist())
                all_predictions.extend(predictions.tolist())

        acc_score = accuracy_score(all_labels, all_predictions)
        loss_value = np.mean(all_losses)
        conf_matrix = confusion_matrix(all_labels, all_predictions)
        plot_confusion_matrix(writer, conf_matrix, train_dataset.categories, epoch)

        print("Epoch: {}/{}. Accuracy: {}. Loss: {}".format(epoch+1, args.num_epochs, acc_score, loss_value))
        writer.add_scalar('Val/Loss', loss_value, epoch)
        writer.add_scalar('Val/Accuracy', acc_score, epoch)
        checkpoint = {
            "epoch": epoch+1,
            "best_acc": best_acc,
            "model_params": model.state_dict(),
            "optimizer": optimizer.state_dict(),
        }
        torch.save(checkpoint, os.path.join(args.checkpoint_dir, "last.pt"))
        if best_acc < acc_score:
            torch.save(checkpoint, os.path.join(args.checkpoint_dir, "best.pt"))
            best_acc = acc_score

if __name__ == '__main__':
    args = get_args()
    train(args)