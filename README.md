MODEL IN "runs/yolov8n_v2/weights/best.pt"

## 1. Setup (once)

Use **Python 3.12**. Run these in PowerShell from the project folder.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
```

Install the packages:

Install PyTorch for your machine from https://pytorch.org first, then `pip install ultralytics==8.4.231`

Every time you open a new terminal, activate the venv again with `.venv\Scripts\Activate.ps1` in Powershell.

## 2. Run it live

```powershell
yolo predict model=runs/yolov8n_v2/weights/best.pt source=0 show=True imgsz=416
```

## 3. Use the model in your own code

```python
from ultralytics import YOLO

model = YOLO("runs/yolov8n_v2/weights/best.pt")
results = model(frame, imgsz=416)        # frame = an OpenCV (BGR) image
for box in results[0].boxes:
    letter = model.names[int(box.cls)]   # "A" ... "Z"
    confidence = float(box.conf)
    x1, y1, x2, y2 = box.xyxy[0].tolist()
```

## 4. Record a live benchmark

Run the live app from the project folder with a condition label:

```powershell
.venv\Scripts\python.exe main.py --condition good_light
```

The run discards the first 3 seconds as warm-up, records the next 60 seconds,
and then closes automatically. Use `--warmup` or `--duration` to change those
values. The app prints the summary and writes
`logs\benchmarks\<condition>_run1.csv` (the next run becomes `_run2.csv`, and
so on). The CSV header records the detected CPU, camera resolution, model input
size and model path.

For the full comparison, collect three runs for each condition:
`good_light`, `low_light`, and `cluttered_bg`. Hold letters naturally while each
run is recording; the app keeps building and speaking words as usual.
