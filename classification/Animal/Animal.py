
from torch.utils.data import Dataset, DataLoader
import os
from PIL import Image

from torchvision.transforms import Compose, ToTensor, Resize


class Animal_Dataset(Dataset):
    def __init__(self, datapath, is_train, transform=None):
        if is_train:
            path_labels = [os.path.join(datapath, "train")]
        else:
            path_labels = [os.path.join(datapath, "test")]

        self.data_list_path = []
        self.label_list = []
        self.categories = []
        for labels in os.listdir(path_labels[0]):
            path_images = [os.path.join(path_labels[0], labels)]
            self.categories.append(labels)
            for images in os.listdir(path_images[0]):
                image = [os.path.join(path_images[0], images)]
                self.data_list_path.append(image)
                self.label_list.append(labels)
        self.transform = transform

    def __len__(self):
        return len(self.label_list)

    def __getitem__(self, index):
        image_path = self.data_list_path[index]
        label = self.label_list[index]
        # image = cv2.imread(image_path[0]).convert('RGB')
        image = Image.open(image_path[0]).convert('RGB')
        if self.transform:
            image = self.transform(image)

        labelmap = [num for num in range(len(self.categories)) if self.categories[num] == label]
        return image, labelmap[0]


if __name__ == '__main__':
    path = "animals"
    transform = Compose([
        ToTensor(),
        Resize((224, 224))
    ])
    dataset = Animal_Dataset(path, False, transform)
    dataloader = DataLoader(
        dataset=dataset,
        batch_size=8,
        shuffle=True,
        drop_last=False,
        num_workers=0
    )
    for image, label in dataloader:
        print(image.shape, label)