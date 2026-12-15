# Laptop inference probe — can this laptop be the demo machine?

Date: 2026-12-16. Purpose: decide whether Person 4's laptop can run the team's
`runs/yolov8n_v2/weights/best.pt` at the 15 FPS target, before the GUI exists.

## Machine and environment

- CPU: 11th Gen Intel Core i5-11400H @ 2.70 GHz (8 torch threads); 15.8 GB RAM; no CUDA GPU.
- Windows; Python 3.14.5 in `.venv-app` (separate from the Person 4 dev `.venv`).
- Installed from pip on 2026-12-16: `torch 2.15.0+cpu`, `torchvision 0.29.2`,
  `ultralytics 8.4.231`, `opencv-python 5.1.0.95`, `onnxruntime 1.32.0`, `numpy 2.5.5`.
- Model: `runs/yolov8n_v2/weights/best.pt` (6.2 MB, 26 classes), `imgsz=416`, `conf=0.25`, `device=cpu`.
- This venv is the only place the inference stack is installed; the Person 4 layer never imports it.

## Method

`scripts/laptop_inference_probe.py`: 12 validation images spread evenly across the
362 files in `asl_yolo/images/val`, 4 passes = 48 timed frames. Three warm-up calls
are excluded. The timed region is the wall clock around `model.predict(frame)`, which
includes preprocessing and post-processing. No camera, no GUI, no smoothing, no TTS.

## Results

| Input frames | n | mean | median | min | max | p95 | implied max FPS (mean) | frames under 66.7 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| validation images as saved (400×400 and 640×480) | 48 | **27.7 ms** | 27.4 ms | 23.8 ms | 45.4 ms | 32.2 ms | 36.1 | 48/48 (100%) |
| same 12 images resized to 640×480 (webcam-like size) | 24 | **26.5 ms** | 25.6 ms | 23.4 ms | 37.4 ms | 30.9 ms | 37.7 | 24/24 (100%) |

Mean boxes per frame on the validation images: 1.08.

## Reading it

- Inference alone uses about 40% of the 66.7 ms per-frame budget at 15 FPS. There is
  roughly 2.4× headroom before camera capture, smoothing, TTS and GUI drawing are added.
- The verdict is "plausible demo machine", not "proven at 15 FPS". The end-to-end loop
  must still be measured with `BenchmarkLogger` once Persons 2–3 deliver the camera and GUI.
- The saved validation images are mostly hand crops, so detection distribution there is
  not the same as a full webcam scene. The latency number is the point of this probe.

## Reproduce

```bash
.venv-app/Scripts/python.exe scripts/laptop_inference_probe.py
```

To rebuild `.venv-app`: `C:/Python314/python.exe -m venv .venv-app` then
`.venv-app/Scripts/python.exe -m pip install ultralytics==8.4.231 onnxruntime==1.32.0 "opencv-python==5.1.0.95"`.
