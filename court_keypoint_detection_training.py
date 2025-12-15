from ultralytics import YOLO
from roboflow import Roboflow

# Keep Roboflow API key out of git repo
from dotenv import load_dotenv
import os


def main() -> None:
    load_dotenv()
    roboflow_api_key = os.getenv("ROBOFLOW_API_KEY")
    if not roboflow_api_key:
        raise RuntimeError("Missing ROBOFLOW_API_KEY in environment (.env).")

    # Download dataset (YOLOv8 pose format) from Roboflow
    rf = Roboflow(api_key=roboflow_api_key)
    project = rf.workspace("fyp-3bwmg").project("reloc2-den7l")
    version = project.version(1)
    dataset = version.download("yolov8")

    # Start from your existing checkpoint instead of base pretrained weights
    model = YOLO("models/best.pt")

    # model = YOLO('yolov8s-pose')
    # Train with augmentations disabled (diagnostic + likely fix for keypoint identity/symmetry issues)
    model.train(
        data="reloc2-1/data.yaml",
        epochs=500,
        imgsz=640,
        batch=16,
        plots=True,

        # --- Recommended overrides (explicitly disable augmentations) ---
        # fliplr=0.0,
        # flipud=0.0,
        # mosaic=0.0,
        # mixup=0.0,
        # copy_paste=0.0,
    )


if __name__ == "__main__":
    main()
