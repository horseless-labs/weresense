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
    # model = YOLO("models/best.pt")

    model = YOLO('yolov8s-pose')
    # Train with augmentations disabled (diagnostic + likely fix for keypoint identity/symmetry issues)
    model.train(
        data="reloc2-1/data.yaml",
        epochs=150,          # Reduced from 500
        batch=8,
        imgsz=640,

        # Early stopping
        patience=30,         # Stop if no improvement for 30 epochs

        # Learning rate & regularization
        lr0=0.001,           # Initial learning rate
        lrf=0.01,            # Final learning rate factor
        weight_decay=0.0005,

        # Disable symmetry-breaking augmentations
        fliplr=0.0,          # No horizontal flip
        flipud=0.0,          # No vertical flip
        mosaic=0.0,          # No mosaic
        mixup=0.0,           # No mixup
        copy_paste=0.0,      # No copy-paste

        # Safe geometric augmentations
        degrees=5.0,         # Small rotation
        translate=0.1,       # Small translation
        scale=0.3,           # Scale variation

        # Color augmentations
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.3,

        # Regularization & training behavior
        dropout=0.1,
        val=True,
        plots=True,
        save=True,
        verbose=True,

        # Model-specific
        conf=0.25,           # Lower confidence threshold during training
    )


if __name__ == "__main__":
    main()
