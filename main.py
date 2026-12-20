import time

import cv2
from ultralytics import YOLO

from stabilizer import BoxSmoother, LabelVoter

MODEL_PATH = "runs/yolov8n_v2/weights/best.pt"
CAMERA = 0
IMG_SIZE = 416
CONFIDENCE = 0.5
HOLD_FRAMES = 12  # frames a letter must be held before it is typed

GREEN = (0, 255, 0)
ORANGE = (0, 165, 255)
WHITE = (255, 255, 255)

model = YOLO(MODEL_PATH)
print("Classes:", list(model.names.values()))

cap = cv2.VideoCapture(CAMERA, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

box_smoother = BoxSmoother()
voter = LabelVoter()

smoothing = True
sentence = ""

hold_count = 0
last_letter = None
typed = False

frames = 0
raw_changes = 0
stable_changes = 0
prev_raw = None
prev_stable = None

fps = 0
prev_time = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Cannot read from webcam")
        break

    # 1. detect the hand
    results = model(frame, imgsz=IMG_SIZE, conf=CONFIDENCE, verbose=False)
    boxes = results[0].boxes

    raw_label = None
    raw_box = None
    raw_conf = 0
    if len(boxes) > 0:
        best = int(boxes.conf.argmax())
        raw_label = model.names[int(boxes.cls[best])]
        raw_box = boxes.xyxy[best].tolist()
        raw_conf = float(boxes.conf[best])

    # 2. anti-flicker
    smooth_box = box_smoother.update(raw_box)
    stable_label = voter.update(raw_label)

    # 3. count how often the letter changes (for the report)
    frames += 1
    if frames > 1:
        if raw_label != prev_raw:
            raw_changes += 1
        if stable_label != prev_stable:
            stable_changes += 1
    prev_raw = raw_label
    prev_stable = stable_label

    # 4. type the letter after it is held for HOLD_FRAMES
    if stable_label == last_letter:
        hold_count += 1
    else:
        last_letter = stable_label
        hold_count = 0
        typed = False

    if stable_label is not None and hold_count >= HOLD_FRAMES and not typed:
        sentence += stable_label
        typed = True
        print("Typed:", stable_label)  # text-to-speech can be added here

    # 5. draw everything
    if smoothing:
        box = smooth_box
        label = stable_label
        color = GREEN
    else:
        box = raw_box
        label = raw_label
        color = ORANGE

    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]

    if box is not None:
        # the frame is flipped, so flip the box x values too
        x1 = int(w - box[2])
        x2 = int(w - box[0])
        y1 = int(box[1])
        y2 = int(box[3])
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        if label is not None:
            cv2.putText(frame, f"{label} {raw_conf:.2f}", (x1, max(y1 - 10, 30)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)

    now = time.time()
    fps = 0.9 * fps + 0.1 * (1 / (now - prev_time))
    prev_time = now

    fps_color = GREEN if fps >= 15 else (0, 0, 255)
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, fps_color, 2)
    cv2.putText(frame, "Anti-flicker: " + ("ON" if smoothing else "OFF"), (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, fps_color, 2)

    cv2.rectangle(frame, (0, h - 50), (w, h), (30, 30, 30), -1)
    cv2.putText(frame, sentence[-40:] + "_", (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 1.0, WHITE, 2)

    # orange bar shows how long until the letter is typed
    if stable_label is not None and not typed:
        bar = int(w * min(hold_count / HOLD_FRAMES, 1))
        cv2.rectangle(frame, (0, h - 55), (bar, h - 50), ORANGE, -1)

    cv2.imshow("ASL Translator", frame)

    # 6. keyboard
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q") or key == 27:
        break
    elif key == ord("s"):
        smoothing = not smoothing
    elif key == ord(" "):
        sentence += " "
    elif key == 8:  # backspace
        sentence = sentence[:-1]
    elif key == ord("c"):
        sentence = ""

cap.release()
cv2.destroyAllWindows()

print("\n--- Summary ---")
print(f"Frames: {frames}")
print(f"Last FPS: {fps:.1f}")
print(f"Raw letter changes: {raw_changes}")
print(f"Stable letter changes: {stable_changes}")
if raw_changes > 0:
    print(f"Flicker reduced by: {100 * (1 - stable_changes / raw_changes):.0f}%")
print("Sentence:", sentence)
