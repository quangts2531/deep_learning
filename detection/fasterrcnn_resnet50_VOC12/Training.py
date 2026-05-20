import os
import argparse

import torch
from torchvision.transforms import Compose, ToTensor, Resize

from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights
from torchmetrics.detection import MeanAveragePrecision
from VOCDataset import VOCDataset
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm.autonotebook import tqdm
import torch.nn as nn
from pprintpp import pprint
import shutil


def get_args():
    parser = argparse.ArgumentParser(description="Train CNN model")
    parser.add_argument("--batch_size", "-b", type=int, default=1)
    parser.add_argument("--lr", "-l", type=float, default=1e-3)
    parser.add_argument("--data_path", "-d", type=str, default="data")
    parser.add_argument("--num_epochs", "-n", type=int, default=50)
    parser.add_argument("--save_path", "-c", type=str, default="trained_models")
    parser.add_argument("--log_path", "-t", type=str, default="tensorboard")
    parser.add_argument("--checkpoint_path", "-p", type=str, default=None)

    args = parser.parse_args()
    return args
def collate_fn (batch):
    images = []
    targets = []
    for image, taget in batch:
        images.append(image)
        targets.append(taget)
    return images, targets

def train(args):
    if os.path.isdir(args.log_path):
        shutil.rmtree(args.log_path)
    os.makedirs(args.log_path)


    if not os.path.isdir(args.save_path):
        os.makedirs(args.save_path)

    writer = SummaryWriter(args.log_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transform = Compose([
        ToTensor()
    ])


    train_dataset =  VOCDataset(root=args.data_path, year="2012", image_set="train", download=False, transform=transform)
    train_dataloader = DataLoader(
        dataset=train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=0,
        collate_fn=collate_fn
    )

    val_dataset = VOCDataset(root=args.data_path, year="2012", image_set="val", download=False, transform=transform)
    val_dataloader = DataLoader(
        dataset=val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
        collate_fn=collate_fn
    )
    num_classes = len(train_dataset.classes)
    num_iters = len(train_dataloader)

    model = fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT, trainable_backbone_layers =1)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor.cls_score = nn.Linear(in_features, num_classes)
    model.roi_heads.box_predictor.bbox_pred = nn.Linear(in_features, num_classes*4)
    model.to(device)

    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9)
    if args.checkpoint_path is not None and os.path.isfile(args.checkpoint_path):
        checkpoint = torch.load(args.checkpoint_path)
        start_epoch = checkpoint["epoch"]
        best_map = checkpoint["best_acc"]
        model.load_state_dict(checkpoint["model_params"])
    else:
        best_map = -1
        start_epoch = 0
    for epoch in range(start_epoch, args.num_epochs):
        model.train()
        progress_bar = tqdm(train_dataloader, colour="BLUE")
        for iter, (images, targets) in enumerate(progress_bar):
            images = [image.to(device) for image in images]
            target_device = [{key: value.to(device) for key, value in target.items()} for target in targets]

            losses= model(images, target_device)
            loss = sum([loss for loss in losses.values()])
            progress_bar.set_description("Epoch: {}/{}. Loss: {:0.4f}".format(epoch + 1, args.num_epochs, loss))

            writer.add_scalar('Train/Loss', loss.item(), epoch * num_iters + iter)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        torch.cuda.empty_cache()
        model.eval()
        progress_bar = tqdm(val_dataloader, colour="YELLOW")
        metric = MeanAveragePrecision(iou_type="bbox")

        for images, targets in progress_bar:
            images = [image.to(device) for image in images]
            with torch.no_grad():
                predicts = model(images)

            predic_to_cpu = [{key: value.to("cpu") for key, value in predict.items()} for predict in predicts]
            metric.update(predic_to_cpu, targets)
            del predicts, images
        map = metric.compute()
        pprint(map)
        checkpoint = {
            "epoch": epoch + 1,
            "best_map": best_map,
            "model_params": model.state_dict(),
            "optimizer": optimizer.state_dict(),
        }
        torch.save(checkpoint, os.path.join(args.save_path, "last.pt"))
        if best_map < map['map']:
            torch.save(checkpoint, os.path.join(args.save_path, "best.pt"))
            best_map = map['map']

        writer.add_scalar('Val/mAP', map['map'], epoch)
        writer.add_scalar('Val/mAP_50', map['map_50'], epoch)
        writer.add_scalar('Val/mAP_75', map['map_75'], epoch)





if __name__ == "__main__":
    args = get_args()
    train(args)


