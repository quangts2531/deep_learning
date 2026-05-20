from ultralytics import YOLO


model = YOLO("output_kaggle/runs/detect/train/weights/best.pt")

# print("Đang quét ảnh...")
# results_img = model.predict(
#     source="img.png",
#     save=True,
#     conf=0.5
# )


print("Đang quét video...")
results_vid = model.predict(
    source="test.mp4",
    save=True,
    show=True,
    conf=0.5
)

print("Hoàn tất! Hãy mở thư mục runs/detect/predict để xem kết quả.")