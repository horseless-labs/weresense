from ultralytics import YOLO

model = YOLO('yolov8n')

results = model.predict("input_videos/video_1.mp4", save=True)
print(results)
print("0"*16)

for box in results[0].boxes:
    print(box.xyxy)