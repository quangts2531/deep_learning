import torch
from torch.utils.data import Dataset, DataLoader
import os
import cv2
import json

from torchvision.transforms import Compose, ToTensor, Resize


class Football_Dataset(Dataset):
    def __init__(self, datapath, is_train, transform=None, is_yolo = False):
        self.is_yolo = is_yolo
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
        return int(len(self.cap_label))

    def __getitem__(self, index):
        for cap, labels in zip(self.cap, self.cap_label):
            total_frame = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            all_bboxs = []
            all_labels = []
            if index >= total_frame:
                index -= total_frame
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            res, frame = cap.read()

            for label in labels:
                if (label["image_id"] == index+1):
                    if not self.is_yolo:
                        x_min, y_min, width, height = label["bbox"]
                        x_max = x_min + width
                        y_max = y_min + height
                        all_bboxs.append([int(x_min), int(y_min), int(x_max), int(y_max)])
                        all_labels.append(label["category_id"])
                    else:
                        x_min, y_min, width, height = label["bbox"]
                        x_center = x_min + width / 2
                        y_center = y_min + height / 2
                        all_bboxs.append([x_center, y_center, width, height])
                        all_labels.append(label["category_id"])
            target = {
                'boxes': torch.FloatTensor(all_bboxs),
                'labels': torch.LongTensor(all_labels),
            }
            cap.release()
            return frame, target

if __name__ == '__main__':
    path = "dataset/football"
    transform = Compose([
        ToTensor(),
        Resize((224, 224))
    ])
    dataset = Football_Dataset(path, True, transform)
    image, target = dataset[1505]
    for box, label in zip(target['boxes'], target['labels']):
        # print(1505)
        cv2.rectangle(image, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), (0, 0, 255), 2)
        cv2.putText(image, f"""{label}""", (int(box[0]), int(box[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (36, 255, 12), 2)

    cv2.imshow("Football", image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
