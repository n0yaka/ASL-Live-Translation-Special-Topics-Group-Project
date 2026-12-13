"""Build asl_yolo_v2/ from the Kaggle zips: MediaPipe finds the hand, the folder name gives the letter.

Needs in the repo folder:
  2.zip, 3.zip                    the Kaggle ASL alphabet datasets (see README / report for links)
  models/hand_landmarker.task     https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
Run:  python prepare_dataset.py
"""
import random
import zipfile
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "asl_yolo_v2"
LETTERS = [chr(c) for c in range(ord("A"), ord("Z") + 1)]
SOURCES = {"2.zip": "ASL_Dataset/Train/", "3.zip": "ASL_Alphabet_Dataset/asl_alphabet_train/"}
PER_LETTER = 600   # per zip and letter; the zips are video frames, so more adds little
BACKGROUNDS = 300  # "nothing" images per zip, kept with empty labels to cut false detections
PAD = 0.15         # landmarks sit on joints, so pad the box to cover the whole hand


def yolo_box(xs, ys):
    """Normalised landmark coords -> padded, clipped YOLO (cx, cy, w, h)."""
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    px, py = (x1 - x0) * PAD, (y1 - y0) * PAD
    x0, x1 = max(0.0, x0 - px), min(1.0, x1 + px)
    y0, y1 = max(0.0, y0 - py), min(1.0, y1 + py)
    return (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0


assert all(abs(a - b) < 1e-9 for a, b in zip(yolo_box([0.4, 0.6], [0.0, 1.0]), (0.5, 0.5, 0.26, 1.0)))


def main():
    detector = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(ROOT / "models" / "hand_landmarker.task")),
        num_hands=1))
    for split in ("train", "val"):
        (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)
    rng = random.Random(0)
    stats = {}

    for zip_name, prefix in SOURCES.items():
        z = zipfile.ZipFile(ROOT / zip_name)
        by_class = {}
        for n in z.namelist():
            if n.startswith(prefix) and n.lower().endswith((".jpg", ".jpeg", ".png")):
                by_class.setdefault(n[len(prefix):].split("/")[0], []).append(n)

        for cls, names in sorted(by_class.items()):
            is_bg = cls.lower() == "nothing"
            if cls not in LETTERS and not is_bg:
                continue  # Space / del are not letters
            picked = sorted(rng.sample(names, min(len(names), BACKGROUNDS if is_bg else PER_LETTER)))
            kept = 0
            for i, name in enumerate(picked):
                data = z.read(name)
                bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if bgr is None:
                    continue
                rgb = np.ascontiguousarray(bgr[:, :, ::-1])
                hands = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)).hand_landmarks
                if is_bg == bool(hands):
                    continue  # letter with no hand found, or a "nothing" image that has a hand
                label = ""
                if hands:
                    cx, cy, w, h = yolo_box([p.x for p in hands[0]], [p.y for p in hands[0]])
                    label = f"{LETTERS.index(cls)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n"
                # Val takes whole blocks of neighbouring frames, so near-identical frames don't
                # land on both sides of the split. Still optimistic: test on your own hands.
                split = "val" if (i // 20) % 7 == 0 else "train"
                stem = f"{Path(zip_name).stem}_{cls}_{i:04d}"
                (OUT / "images" / split / f"{stem}.jpg").write_bytes(data)
                (OUT / "labels" / split / f"{stem}.txt").write_text(label)
                kept += 1
            stats[f"{zip_name}/{cls}"] = (kept, len(picked))
            print(f"{zip_name} {cls}: kept {kept}/{len(picked)}", flush=True)

    dropped = {k: v for k, v in stats.items() if v[0] < 0.5 * v[1]}
    print("classes that lost over half their images:", dropped or "none")
    (OUT / "data.yaml").write_text(
        "# new auto-labelled data plus the original asl_yolo training images\n"
        "train: [images/train, ../asl_yolo/images/train]\n"
        "val: images/val\n"
        f"nc: {len(LETTERS)}\n"
        f"names: {LETTERS}\n")


if __name__ == "__main__":
    main()
