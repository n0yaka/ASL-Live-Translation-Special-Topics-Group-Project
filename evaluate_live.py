import csv

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ultralytics import YOLO

from stabilizer import LabelVoter

MODEL_PATH = "runs/yolov8n_v2/weights/best.pt"
CAMERA = 0
IMG_SIZE = 416
CONFIDENCE = 0.5
LETTERS = "ABCDEFGHIKLMNOPQRSTUVWXY"  # J and Z need movement, so they are skipped
SAMPLES = 30  # predictions recorded for each letter


def save_confusion_matrix(results, column, title, filename):
    tested = [l for l in LETTERS if any(r["true"] == l for r in results)]
    predicted = list(model.names.values()) + ["none"]

    matrix = [[0] * len(predicted) for _ in tested]
    for r in results:
        row = tested.index(r["true"])
        col = predicted.index(r[column] or "none")
        matrix[row][col] += 1

    for row in matrix:
        total = sum(row)
        for j in range(len(row)):
            row[j] = row[j] / total if total > 0 else 0

    plt.figure(figsize=(14, 9))
    plt.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
    plt.xticks(range(len(predicted)), predicted)
    plt.yticks(range(len(tested)), tested)
    plt.xlabel("Predicted letter")
    plt.ylabel("Letter signed")
    plt.title(title)
    plt.colorbar()
    for i in range(len(tested)):
        for j in range(len(predicted)):
            if matrix[i][j] > 0:
                text_color = "white" if matrix[i][j] > 0.5 else "black"
                plt.text(j, i, f"{matrix[i][j]:.2f}", ha="center", va="center", fontsize=7, color=text_color)
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()


model = YOLO(MODEL_PATH)
cap = cv2.VideoCapture(CAMERA, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
voter = LabelVoter()

results = []
index = 0
recording = False
count = 0

while index < len(LETTERS):
    ret, frame = cap.read()
    if not ret:
        print("Cannot read from webcam")
        break

    output = model(frame, imgsz=IMG_SIZE, conf=CONFIDENCE, verbose=False)
    boxes = output[0].boxes

    raw_label = None
    if len(boxes) > 0:
        best = int(boxes.conf.argmax())
        raw_label = model.names[int(boxes.cls[best])]
    stable_label = voter.update(raw_label)

    target = LETTERS[index]
    if recording:
        results.append({"true": target, "raw": raw_label, "stable": stable_label})
        count += 1
        if count >= SAMPLES:
            recording = False
            index += 1

    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]
    cv2.putText(frame, f"Sign the letter: {target}  ({index + 1}/{len(LETTERS)})", (10, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
    cv2.putText(frame, f"Model sees: {raw_label}   Stable: {stable_label}", (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    if recording:
        cv2.putText(frame, f"Recording {count}/{SAMPLES} - keep holding", (10, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    else:
        cv2.putText(frame, "Hold the sign and press SPACE  (n = skip, q = quit)", (10, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.imshow("ASL Accuracy Test", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q") or key == 27:
        break
    elif key == ord(" ") and not recording:
        recording = True
        count = 0
    elif key == ord("n") and not recording:
        index += 1

cap.release()
cv2.destroyAllWindows()

if len(results) == 0:
    print("No results recorded")
else:
    print(f"\n{'Letter':<8}{'Raw':>8}{'Stable':>10}")
    rows = []
    for letter in LETTERS:
        letter_results = [r for r in results if r["true"] == letter]
        if len(letter_results) == 0:
            continue
        raw_acc = sum(r["raw"] == letter for r in letter_results) / len(letter_results)
        stable_acc = sum(r["stable"] == letter for r in letter_results) / len(letter_results)
        rows.append([letter, round(raw_acc, 3), round(stable_acc, 3)])
        print(f"{letter:<8}{raw_acc:>8.0%}{stable_acc:>10.0%}")

    raw_total = sum(r["raw"] == r["true"] for r in results) / len(results)
    stable_total = sum(r["stable"] == r["true"] for r in results) / len(results)
    print(f"\nOverall accuracy - raw: {raw_total:.1%}   with anti-flicker: {stable_total:.1%}")

    with open("accuracy_results.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["letter", "raw_accuracy", "stable_accuracy"])
        writer.writerows(rows)
        writer.writerow(["OVERALL", round(raw_total, 3), round(stable_total, 3)])

    save_confusion_matrix(results, "raw", f"Raw model (accuracy {raw_total:.1%})", "confusion_raw.png")
    save_confusion_matrix(results, "stable", f"With anti-flicker (accuracy {stable_total:.1%})", "confusion_stable.png")
    print("Saved accuracy_results.csv, confusion_raw.png and confusion_stable.png")
