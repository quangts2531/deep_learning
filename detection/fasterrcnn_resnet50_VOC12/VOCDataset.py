import torch
from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights
from torchvision.datasets import VOCDetection
from pprintpp import pprint
from torchvision.transforms.v2 import Compose, ToTensor


class VOCDataset(VOCDetection):
    def __init__(self, root, year, image_set, download, transform):
        super().__init__(root, year, image_set, download, transform)
        self.classes = ["background", "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair",
                        "cow", "diningtable", "dog", "horse", "motorbike", "person", "pottedplant", "sheep", "sofa",
                        "train","tvmonitor"
        ]

    def __getitem__(self, item):
        image, all_target = super().__getitem__(item)
        target = {}

        bboxs = []
        labels = []
        for object in all_target['annotation']['object']:
            bbox = object['bndbox']
            bboxs.append([int(bbox['xmin']), int(bbox['ymin']), int(bbox['xmax']), int(bbox['ymax'])])

            labels.append(self.classes.index(object['name']))
        target = {
            'boxes': torch.FloatTensor(bboxs),
            'labels': torch.LongTensor(labels),
        }


        return image, target


if __name__ == "__main__":
    transform = Compose([
        ToTensor()
    ])
    model = fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT)

    datasets = VOCDataset(root="data", year="2012", image_set="train", download=False, transform=transform)

    image, target = datasets[100]
    print(type (image))

    model.train()
    loss = model([image], [target])
    pprint(loss)