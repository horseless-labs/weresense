from ultralytics import YOLO

from dotenv import load_dotenv
import os

load_dotenv()
roboflow_api_key = os.getenv("ROBOFLOW_API_KEY")
print(roboflow_api_key)
exit()
model = YOLO('yolov8m')

results = model.predict("input_videos/video_1.mp4", save=True)
print(results)
print("0"*16)

for box in results[0].boxes:
    print(box.xyxy)