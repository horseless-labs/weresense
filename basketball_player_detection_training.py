from ultralytics import YOLO

model = YOLO("models/ball_detector.pt")

#results = model.predict("input_videos/video_1.mp4", save=True)
results = model.track("input_videos/video_1.mp4", save=True)
print(results)
print("0" * 32)
for box in results[0].boxes:
    print(box)