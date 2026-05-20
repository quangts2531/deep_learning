import os
import cv2
import json

from torchvision.transforms import Compose, ToTensor, Resize

raw_path = "dataset/football"
for data_name in os.listdir(raw_path):
    print(data_name)

    create_label_path = "yolo8_dataset/football/labels/{}".format(data_name)
    create_image_path = "yolo8_dataset/football/images/{}".format(data_name)
    os.makedirs(create_label_path, exist_ok=True)
    os.makedirs(create_image_path, exist_ok=True)

    data_path = os.path.join(raw_path, data_name)
    for clip_name in os.listdir(data_path):
        print(clip_name)
        clip_path = os.path.join(data_path,clip_name)
        path_cap = [file for file in os.listdir(clip_path) if file.endswith('.mp4')]
        path_label = [file for file in os.listdir(clip_path) if file.endswith('.json')]

        caps = cv2.VideoCapture(os.path.join(clip_path, path_cap[0]))
        with open(os.path.join(clip_path, path_label[0])) as player_file:
            labels = json.loads(player_file.read())

        for index in range(int(caps.get(cv2.CAP_PROP_FRAME_COUNT))):
            print("Frame {}/{}".format(index,int(caps.get(cv2.CAP_PROP_FRAME_COUNT))))
            label_file_path = "yolo8_dataset/football/labels/{}/{}_{}.txt".format(data_name,clip_name,index)
            image_file_path = "yolo8_dataset/football/images/{}/{}_{}.jpg".format(data_name, clip_name, index)

            caps.set(cv2.CAP_PROP_POS_FRAMES, index)
            res, frame = caps.read()
            cv2.imwrite(image_file_path, frame)

            image_shape = frame.shape
            with open(label_file_path, "w") as label_file:
                for label in labels["annotations"]:
                    if (label["image_id"] == index+1) and label["category_id"] in [3,4]:
                        x_min, y_min, width, height = label["bbox"]
                        x_center = x_min + width / 2
                        y_center = y_min + height / 2
                        boxs = "{} {:.6f} {:.6f} {:.6f} {:.6f}".format(
                            int(label["category_id"])-3,
                            x_center / image_shape[1],
                            y_center / image_shape[0],
                            width / image_shape[1],
                            height / image_shape[0]
                        )
                        label_file.write("{}\n".format(boxs))
