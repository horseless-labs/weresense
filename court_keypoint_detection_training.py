from ultralytics import YOLO
from roboflow import Roboflow

# This keeps Roboflow API key out of git repo
from dotenv import load_dotenv
import os

load_dotenv()
roboflow_api_key = os.getenv("ROBOFLOW_API_KEY")

rf = Roboflow(api_key=roboflow_api_key)
project = rf.workspace("fyp-3bwmg").project("reloc2-den7l")
version = project.version(1)
dataset = version.download("yolov8")

model = YOLO('yolov8m-pose')
model.train(
    data="Basketball-Players-17/data.yaml",
    epochs=500,
    imgsz=640,
    batch=16,
    plots=True
)