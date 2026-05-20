import torch
from torch.utils.data import Dataset, DataLoader
import os
import cv2
import json
import numpy as np

from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights
from pprintpp import pprint
import torchvision.transforms as transforms

from torchvision.transforms import Compose, ToTensor, Resize


class Football_Dataset(Dataset):
    def __init__(self, datapath, is_train, transform=None):
        self.cap = []
        self.cap_label = []

        if is_train:
            datapath = os.path.join(datapath, "train")
        else:
            datapath = os.path.join(datapath, "test")

        if datapath is not None:
            all_path = [os.path.join(datapath, data) for data in os.listdir(datapath)]
        else:
            print(f"""No data path provided for {datapath}""")
            exit(0)

        for path in all_path:
            path_cap = [file for file in os.listdir(path) if file.endswith('.mp4')]
            path_label = [file for file in os.listdir(path) if file.endswith('.json')]

            cap = cv2.VideoCapture(os.path.join(path, path_cap[0]))
            self.cap.append(cap)

            with open(os.path.join(path, path_label[0])) as player_file:
                list_json = json.loads(player_file.read())
                self.cap_label.append(list_json["annotations"])
        self.transform = transform

    def __len__(self):
        return len(self.cap_label)

    def __getitem__(self, index):
        for cap, labels in zip(self.cap, self.cap_label):
            total_frame = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            all_bboxs = []
            all_labels = []
            box_field = []
            if index >= total_frame:
                index -= total_frame
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, index - 1)
            res, frame = cap.read()

            # image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) / 255
            # images = torch.from_numpy(np.transpose(image, (2, 0, 1))).float().to(device)

            for label in labels:
                if (label["imaimage.show()ge_id"] == index):
                    if label["category_id"] != 1:
                        x_min, y_min, width, height = label["bbox"]
                        x_max = x_min + width
                        y_max = y_min + height
                        all_bboxs.append([int(x_min), int(y_min), int(x_max), int(y_max)])
                        all_labels.append(label["category_id"])



            target = {
                'boxes': torch.FloatTensor(all_bboxs),
                'labels': torch.LongTensor(all_labels),
            }
            cap.release()
            # frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            return frame, target

if __name__ == '__main__':
    path = "data/football"
    transform = Compose([
        ToTensor(),
        Resize((224, 224))
    ])
    dataset = Football_Dataset(path, True, transform)

    image, target = dataset[266]

    print(target)


    model = fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT)
    model.train()
    loss = model([image], [target])
    pprint(loss)
