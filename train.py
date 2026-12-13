from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent     # the repo folder, wherever it's cloned

if __name__ == "__main__":                 # required on Windows, harmless on Linux
    model = YOLO("yolov8n.pt")
    model.train(
        data=str(ROOT / "asl_yolo_v2" / "data.yaml"),
        epochs=50,                         # ~8x more images per epoch than the first run
        imgsz=416,
        batch=32,
        patience=10,
        cache=False,                       # ~36k images would need ~19 GB of RAM
        workers=8,
        device=0,
        project=str(ROOT / "runs"),
        name="yolov8n_v2",
    )