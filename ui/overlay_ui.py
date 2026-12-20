import time
from typing import List, Optional, Tuple
import cv2
import numpy as np

# Standardized detection format: (x1, y1, x2, y2, letter, confidence)
Detection = Tuple[int, int, int, int, str, float]


def yolo_boxes_to_detections(results, model_names: dict) -> List[Detection]:
    """
    Helper to convert raw Ultralytics YOLOv8 results into the standardized
    Detection list expected by ASLOverlayUI.
    """
    detections: List[Detection] = []
    if not results or len(results) == 0 or results[0].boxes is None:
        return detections

    for box in results[0].boxes:
        letter = str(model_names[int(box.cls)])
        confidence = float(box.conf)
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        detections.append((x1, y1, x2, y2, letter, confidence))

    return detections


class ASLOverlayUI:
    """
    Real-Time Sign Language Alphabet Translator HUD & Visual Overlay Renderer.
    Designed for high contrast, low latency, and accessible readability.
    """

    def __init__(self, window_name: str = "WIG3007 - Real-Time ASL Alphabet Translator"):
        self.window_name = window_name
        self.font = cv2.FONT_HERSHEY_SIMPLEX

        # Color palette (BGR format)
        self.color_high_conf = (80, 220, 100)   # Green (>= 75% confidence)
        self.color_med_conf = (0, 195, 255)     # Amber/Orange (50% - 74% confidence)
        self.color_low_conf = (80, 80, 240)     # Red (< 50% confidence)
        self.color_hud_bg = (25, 25, 30)        # Dark slate background
        self.color_text = (245, 245, 245)       # Crisp off-white text
        self.color_accent = (255, 200, 60)      # Cyan/Gold highlight

    def _get_box_color(self, confidence: float) -> Tuple[int, int, int]:
        if confidence >= 0.75:
            return self.color_high_conf
        elif confidence >= 0.50:
            return self.color_med_conf
        return self.color_low_conf

    def _draw_corner_box(
        self,
        frame: np.ndarray,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        color: Tuple[int, int, int],
        thickness: int = 2,
    ) -> None:
        """Draws a clean bounding box with bold corner brackets."""
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

        corner_len = max(12, min((x2 - x1) // 4, (y2 - y1) // 4))
        c_thick = thickness + 2

        # Top-left
        cv2.line(frame, (x1, y1), (x1 + corner_len, y1), color, c_thick)
        cv2.line(frame, (x1, y1), (x1, y1 + corner_len), color, c_thick)
        # Top-right
        cv2.line(frame, (x2, y1), (x2 - corner_len, y1), color, c_thick)
        cv2.line(frame, (x2, y1), (x2, y1 + corner_len), color, c_thick)
        # Bottom-left
        cv2.line(frame, (x1, y2), (x1 + corner_len, y2), color, c_thick)
        cv2.line(frame, (x1, y2), (x1, y2 - corner_len), color, c_thick)
        # Bottom-right
        cv2.line(frame, (x2, y2), (x2 - corner_len, y2), color, c_thick)
        cv2.line(frame, (x2, y2), (x2, y2 - corner_len), color, c_thick)

    def _draw_top_hud(
        self,
        frame: np.ndarray,
        fps: float,
        active_letter: str,
        active_conf: float,
        status_note: str = "",
    ) -> None:
        """Renders top bar with dynamic spacing so text never overlaps."""
        h, w, _ = frame.shape
        bar_height = 52

        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, bar_height), self.color_hud_bg, -1)
        cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)

        # Left: App Title
        title_text = "ASL TRANSLATOR"
        (title_w, _), _ = cv2.getTextSize(title_text, self.font, 0.62, 2)
        cv2.putText(
            frame,
            title_text,
            (14, 33),
            self.font,
            0.62,
            self.color_text,
            2,
            cv2.LINE_AA,
        )

        # Right: FPS Indicator (Green if >= 15 FPS target, Red if below)
        fps_color = self.color_high_conf if fps >= 15.0 else self.color_low_conf
        fps_text = f"FPS: {fps:.1f}"
        (fps_w, _), _ = cv2.getTextSize(fps_text, self.font, 0.62, 2)
        cv2.putText(
            frame,
            fps_text,
            (w - fps_w - 14, 33),
            self.font,
            0.62,
            fps_color,
            2,
            cv2.LINE_AA,
        )

        # Center: Active Prediction Badge (dynamically centered in remaining space)
        if active_letter:
            if active_conf > 0:
                pred_text = f"Sign: {active_letter} ({active_conf * 100:.0f}%)"
                pred_color = self._get_box_color(active_conf)
            else:
                pred_text = f"Sign: {active_letter}"
                pred_color = self.color_high_conf
        else:
            pred_text = "Sign: --"
            pred_color = (175, 175, 175)

        (pred_w, _), _ = cv2.getTextSize(pred_text, self.font, 0.64, 2)
        gap_left = 14 + title_w + 16
        gap_right = w - fps_w - 14 - 16
        pred_x = max(gap_left, (gap_left + gap_right - pred_w) // 2)

        cv2.putText(
            frame,
            pred_text,
            (pred_x, 33),
            self.font,
            0.64,
            pred_color,
            2,
            cv2.LINE_AA,
        )

        # Optional status badge underneath the top bar with dark pill for readability
        if status_note:
            (nw, nh), baseline = cv2.getTextSize(status_note, self.font, 0.46, 1)
            pill_x1, pill_y1 = 10, bar_height + 6
            pill_x2, pill_y2 = min(w - 10, pill_x1 + nw + 14), pill_y1 + nh + baseline + 8

            pill_overlay = frame.copy()
            cv2.rectangle(pill_overlay, (pill_x1, pill_y1), (pill_x2, pill_y2), self.color_hud_bg, -1)
            cv2.addWeighted(pill_overlay, 0.72, frame, 0.28, 0, frame)

            cv2.putText(
                frame,
                status_note,
                (pill_x1 + 7, pill_y2 - baseline - 3),
                self.font,
                0.46,
                self.color_accent,
                1,
                cv2.LINE_AA,
            )

    def _draw_bottom_panel(
        self,
        frame: np.ndarray,
        formed_text: str,
        hold_progress: float = 0.0,
        auto_space_remaining: float = 0.0,
    ) -> None:
        """Renders caption box, hold bar, auto-space countdown, and key hints."""
        h, w, _ = frame.shape
        panel_height = 95
        y_top = h - panel_height

        overlay = frame.copy()
        cv2.rectangle(overlay, (0, y_top), (w, h), self.color_hud_bg, -1)
        cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
        cv2.line(frame, (0, y_top), (w, y_top), self.color_accent, 2)

        # Hold-to-type progress bar right above the caption panel
        if hold_progress > 0.0:
            clamped = min(max(hold_progress, 0.0), 1.0)
            bar_w = int(w * clamped)
            cv2.rectangle(frame, (0, y_top - 7), (w, y_top - 1), (45, 45, 55), -1)
            cv2.rectangle(frame, (0, y_top - 7), (bar_w, y_top - 1), self.color_med_conf, -1)

        # Label
        cv2.putText(
            frame,
            "TRANSLATED TEXT:",
            (14, y_top + 24),
            self.font,
            0.50,
            self.color_accent,
            1,
            cv2.LINE_AA,
        )

        # Countdown while a non-empty word is waiting for the no-hand pause.
        if auto_space_remaining > 0.0:
            countdown = f"AUTO-SPACE IN {auto_space_remaining:.1f} s"
            (countdown_w, _), _ = cv2.getTextSize(countdown, self.font, 0.50, 1)
            countdown_color = (
                self.color_low_conf if auto_space_remaining <= 3.0 else self.color_med_conf
            )
            cv2.putText(
                frame,
                countdown,
                (w - countdown_w - 14, y_top + 24),
                self.font,
                0.50,
                countdown_color,
                1,
                cv2.LINE_AA,
            )

        # Blinking cursor effect
        cursor = "_" if int(time.time() * 2) % 2 == 0 else " "
        display_str = (formed_text[-36:] if formed_text else "") + cursor

        cv2.putText(
            frame,
            display_str,
            (14, y_top + 60),
            self.font,
            0.92,
            self.color_text,
            2,
            cv2.LINE_AA,
        )

        # Controls Hint (sized to fit cleanly inside 640px wide webcams)
        controls = "[S] Smooth  [M] Mirror  [SPACE] Space  [BKSP] Del  [C] Clear  [Q] Quit"
        cv2.putText(
            frame,
            controls,
            (14, h - 10),
            self.font,
            0.42,
            (190, 190, 200),
            1,
            cv2.LINE_AA,
        )

    def render(
        self,
        frame: np.ndarray,
        detections: List[Detection],
        fps: float,
        formed_text: str = "",
        status_note: str = "",
        hold_progress: float = 0.0,
        auto_space_remaining: float = 0.0,
        box_color: Optional[Tuple[int, int, int]] = None,
    ) -> np.ndarray:
        """
        Main entry point called every frame by main.py.

        Args:
            frame: BGR image from OpenCV webcam.
            detections: List of (x1, y1, x2, y2, letter, confidence).
            fps: Current smoothed frames-per-second float.
            formed_text: Accumulated translated letters/words.
            status_note: Optional status banner under the top HUD.
            hold_progress: Float from 0.0 to 1.0 showing hold-to-type progress.
            auto_space_remaining: Seconds until auto-space inserts a space;
                0.0 hides the countdown.
            box_color: Optional BGR override color (e.g., orange in raw mode).

        Returns:
            Annotated BGR frame ready for cv2.imshow().
        """
        output = frame.copy()
        h, w, _ = output.shape

        top_letter = ""
        top_conf = 0.0

        for x1, y1, x2, y2, letter, conf in detections:
            # Clamp coordinates safely inside frame bounds
            x1, y1 = max(0, int(x1)), max(0, int(y1))
            x2, y2 = min(w - 1, int(x2)), min(h - 1, int(y2))
            if x2 <= x1 or y2 <= y1:
                continue

            if letter and conf >= top_conf:
                top_conf = conf
                top_letter = letter

            color = box_color if box_color is not None else self._get_box_color(conf)
            self._draw_corner_box(output, x1, y1, x2, y2, color, thickness=2)

            if letter:
                label = f"{letter}  {conf * 100:.0f}%" if conf > 0 else letter
                (lw, lh), baseline = cv2.getTextSize(label, self.font, 0.66, 2)
                pill_y1 = max(56, y1 - lh - baseline - 8)
                pill_y2 = pill_y1 + lh + baseline + 6

                cv2.rectangle(output, (x1, pill_y1), (x1 + lw + 12, pill_y2), color, -1)
                cv2.putText(
                    output,
                    label,
                    (x1 + 6, pill_y2 - baseline - 2),
                    self.font,
                    0.66,
                    (15, 15, 20),
                    2,
                    cv2.LINE_AA,
                )

        self._draw_top_hud(output, fps, top_letter, top_conf, status_note=status_note)
        self._draw_bottom_panel(
            output,
            formed_text,
            hold_progress=hold_progress,
            auto_space_remaining=auto_space_remaining,
        )
        return output


# ==============================================================================
# STANDALONE TEST RUNNER (Command: python -m ui.overlay_ui)
# ==============================================================================
if __name__ == "__main__":
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam (source=0). Check camera permissions.")

    ui = ASLOverlayUI()
    formed_text = "HELLO "
    mock_letters = ["W", "O", "R", "L", "D"]
    letter_idx = 0
    last_switch = time.time()
    prev_time = time.time()
    smoothed_fps = 30.0

    print("Running UI Standalone Mock Test...")
    print("Controls: [ENTER] Add mock letter | [SPACE] Space | [BKSP] Delete | [C] Clear | [Q] Quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        now = time.time()
        dt = max(now - prev_time, 1e-6)
        smoothed_fps = 0.9 * smoothed_fps + 0.1 * (1.0 / dt)
        prev_time = now

        elapsed = now - last_switch
        if elapsed >= 2.0:
            letter_idx = (letter_idx + 1) % len(mock_letters)
            last_switch = now
            elapsed = 0.0

        current_letter = mock_letters[letter_idx]
        box_w, box_h = 220, 240
        cx, cy = w // 2, h // 2 - 20
        mock_detections: List[Detection] = [
            (cx - box_w // 2, cy - box_h // 2, cx + box_w // 2, cy + box_h // 2, current_letter, 0.92)
        ]

        rendered_frame = ui.render(
            frame=frame,
            detections=mock_detections,
            fps=smoothed_fps,
            formed_text=formed_text,
            status_note="MOCK TEST MODE (Press ENTER to add letter)",
            hold_progress=min(elapsed / 2.0, 1.0),
        )

        cv2.imshow(ui.window_name, rendered_frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == 27:
            break
        elif key == 13:
            formed_text += current_letter
        elif key == 32:
            formed_text += " "
        elif key in (8, 127):
            formed_text = formed_text[:-1]
        elif key == ord("c"):
            formed_text = ""

    cap.release()
    cv2.destroyAllWindows()
