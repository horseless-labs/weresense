from ultralytics import YOLO
from roboflow import Roboflow

# This keeps Roboflow API key out of git repo
from dotenv import load_dotenv
import os

load_dotenv()
roboflow_api_key = os.getenv("ROBOFLOW_API_KEY")

# Load basketball players dataset programmatically
rf = Roboflow(api_key=roboflow_api_key)
project = rf.workspace("workspace-5ujvu").project("basketball-players-fy4c2-vfsuv")
version = project.version(17)
dataset = version.download("yolov8")
                
# 100 epochs to train the player detection model
# 250 epochs to train the ball detection model
# Tutorial mentions no changes to the code, not even using the player detector
# as a basis to start the ball detection.
# Too early to tell where he's going with this.
model = YOLO('yolov8m')
model.train(
    data="Basketball-Players-17/data.yaml",
    epochs=250,
    imgsz=640,
    batch=8,
    plots=True
)

# Run inference on a video (demo)
results = model.predict("input_videos/video_1.mp4", save=True)
print(results)
print("0"*16)

for box in results[0].boxes:
    print(box.xyxy)