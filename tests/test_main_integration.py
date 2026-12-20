"""Camera-free wiring test for the real app loop in ``main.py``.

The real ``SpeechController`` / ``WordBuilder`` are kept and only the camera,
YOLO model, overlay renderer and TTS engine are replaced.  This checks the
Person 3 <-> Person 4 glue: one feed per frame, the displayed sentence and
progress bar come from the word builder, each letter and finished word is spoken once, the
keys act on the same builder, and the TTS worker is shut down on exit.

Runs in the Person 4 environment (no OpenCV, torch or numpy needed).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
MAIN_PY = ROOT / "main.py"
STEP = 0.05  # 20 FPS simulated frames


# --------------------------------------------------------------------- fakes
class _Loose:
    """Wrapper allowing int()/float() and .tolist() like an ultralytics tensor."""

    def __init__(self, value):
        self.value = value

    def __int__(self):
        return int(self.value)

    def __float__(self):
        return float(self.value)

    def tolist(self):
        value = self.value
        if isinstance(value, (list, tuple)):
            return [float(v) if isinstance(v, (int, float)) else v for v in value]
        return value


class _Vec:
    def __init__(self, values):
        self.values = list(values)

    def __len__(self):
        return len(self.values)

    def __getitem__(self, index):
        value = self.values[index]
        return value if isinstance(value, _Loose) else _Loose(value)

    def argmax(self):
        return max(range(len(self.values)), key=lambda i: self.values[i])


class _Boxes:
    def __init__(self, detections):
        self.conf = _Vec([d[1] for d in detections])
        self.cls = _Vec([d[0] for d in detections])
        self.xyxy = _Vec([_Loose(list(d[2])) for d in detections])

    def __len__(self):
        return len(self.conf)


class _FakeModel:
    names = {i: chr(65 + i) for i in range(26)}

    def __init__(self, path):
        self.path = path
        self.calls = 0

    def __call__(self, frame, **kwargs):
        self.calls += 1
        letter, conf = frame.letter, frame.conf
        if not letter:
            return [SimpleNamespace(boxes=_Boxes([]))]
        box = (120.0, 140.0, 240.0, 300.0)
        return [SimpleNamespace(boxes=_Boxes([(ord(letter) - 65, conf, box)]))]


class _Frame:
    """Stands in for a 640x480 BGR OpenCV frame."""

    shape = (480, 640, 3)

    def __init__(self, letter, conf):
        self.letter = letter
        self.conf = conf


class _FakeTTS:
    instances: list["_FakeTTS"] = []

    def __init__(self, *args, **kwargs):
        self.spoken: list[str] = []
        self.enabled = True
        self.shutdown_calls = 0
        _FakeTTS.instances.append(self)

    def speak(self, text, interrupt=False):
        self.spoken.append(text)

    def set_enabled(self, enabled):
        self.enabled = bool(enabled)

    def is_enabled(self):
        return self.enabled

    def shutdown(self):
        self.shutdown_calls += 1


class _FakeUI:
    instances: list["_FakeUI"] = []
    window_name = "fake-window"

    def __init__(self, *args, **kwargs):
        self.renders: list[dict] = []
        _FakeUI.instances.append(self)

    def render(self, *, frame, detections, fps, formed_text="", status_note="",
               hold_progress=0.0, auto_space_remaining=0.0, box_color=None):
        self.renders.append(
            {
                "sentence": formed_text,
                "hold_progress": float(hold_progress),
                "auto_space_remaining": float(auto_space_remaining),
                "detections": detections,
                "status_note": status_note,
                "box_color": box_color,
            }
        )
        return frame


class _Scenario:
    """Scripted camera frames + fake clock + stub cv2 module for one run."""

    def __init__(self, frames):
        self.frames = list(frames)
        self.now = 100.0
        self.last_key = 255
        self.released = False
        self.windows_destroyed = 0

    def frame(self, letter, key=255, conf=0.95, dt=STEP):
        self.frames.append({"letter": letter, "conf": conf, "key": key, "dt": dt})

    def make_cv2(self):
        scenario = self

        class VideoCapture:
            def __init__(self, source, backend=None):
                self.source = source

            def isOpened(self):
                return True

            def set(self, prop, value):
                return True

            def read(self):
                if not scenario.frames:
                    return False, None
                item = scenario.frames.pop(0)
                scenario.now += item["dt"]
                scenario.last_key = item["key"]
                return True, _Frame(item["letter"], item["conf"])

            def release(self):
                scenario.released = True

        def wait_key(ms):
            return scenario.last_key

        def destroy_all():
            scenario.windows_destroyed += 1

        return SimpleNamespace(
            CAP_DSHOW=700,
            CAP_PROP_BUFFERSIZE=38,
            VideoCapture=VideoCapture,
            flip=lambda frame, code: frame,
            imshow=lambda name, image: None,
            waitKey=wait_key,
            destroyAllWindows=destroy_all,
        )


def _load_main_with(scenario):
    """Import a fresh copy of main.py against stubbed cv2 / ultralytics / ui."""
    saved = {}
    stubs = {
        "cv2": scenario.make_cv2(),
        "ultralytics": SimpleNamespace(YOLO=_FakeModel),
        "ui": SimpleNamespace(ASLOverlayUI=_FakeUI),
    }
    for name, module in stubs.items():
        saved[name] = sys.modules.get(name)
        sys.modules[name] = module
    root_text = str(ROOT)
    added_root = root_text not in sys.path
    if added_root:
        sys.path.insert(0, root_text)
    try:
        spec = importlib.util.spec_from_file_location("asl_main_under_test", MAIN_PY)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        for name, previous in saved.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous
        if added_root:
            sys.path.remove(root_text)
    module.cv2 = stubs["cv2"]
    module.time = SimpleNamespace(monotonic=lambda: scenario.now, time=lambda: scenario.now)
    module.TTSEngine = _FakeTTS
    return module


@pytest.fixture(autouse=True)
def _fresh_fakes():
    _FakeTTS.instances.clear()
    _FakeUI.instances.clear()
    yield


# --------------------------------------------------------------------- tests
def test_camera_letters_are_spoken_then_word_once_after_auto_space():
    scenario = _Scenario([])
    # 34 raw frames per letter at 20 FPS: the voter needs 6 votes to settle,
    # then WordBuilder holds for 0.8 s. 260 empty frames = 13 s of no hand:
    # 6 voter frames settle on None, then the 10 s auto-space timer must run.
    for _ in range(34):
        scenario.frame("H")
    for _ in range(34):
        scenario.frame("I")
    for i in range(260):
        scenario.frame(None, key=ord("q") if i == 259 else 255)

    main = _load_main_with(scenario)
    assert main.AUTO_SPACE_TIME == 10.0
    main.main()

    tts = _FakeTTS.instances[0]
    ui = _FakeUI.instances[0]
    assert tts.spoken == ["H", "I", "HI"]        # each letter, then whole word once
    assert tts.shutdown_calls == 1
    assert scenario.released and scenario.windows_destroyed == 1

    assert ui.renders[-1]["sentence"] == "HI "
    assert max(r["hold_progress"] for r in ui.renders) > 0.9
    # Flicker-free held sign: no repeated letters during the hold.
    sentences = [r["sentence"] for r in ui.renders]
    assert sentences[33] == "H"
    assert sentences[67] == "HI"
    assert set(sentences) == {"", "H", "HI", "HI "}
    assert sentences[-1] == "HI "

    # The HUD receives a live countdown: 10.0 s on the first no-hand frame,
    # then one frame less every 0.05 s until the space fires 10 s later.
    renders = ui.renders
    countdown_start = next(
        i for i, render in enumerate(renders)
        if render["auto_space_remaining"] > 0.0
    )
    assert renders[countdown_start]["auto_space_remaining"] == pytest.approx(10.0)
    assert renders[countdown_start + 50]["auto_space_remaining"] == pytest.approx(7.5)
    close_index = next(i for i, render in enumerate(renders) if render["sentence"] == "HI ")
    assert 200 <= close_index - countdown_start <= 201
    assert renders[close_index]["auto_space_remaining"] == 0.0


def test_space_backspace_clear_act_on_the_same_builder_and_speak_once():
    scenario = _Scenario([])
    for _ in range(34):
        scenario.frame("H")
    for _ in range(34):
        scenario.frame("I")
    scenario.frame(None, key=32)          # SPACE: close + speak now
    scenario.frame(None, key=8)           # BACKSPACE: remove the space
    scenario.frame(None, key=ord("c"))    # C: clear everything
    scenario.frame(None, key=255)
    scenario.frame(None, key=ord("q"))

    main = _load_main_with(scenario)
    main.main()

    tts = _FakeTTS.instances[0]
    ui = _FakeUI.instances[0]
    assert tts.spoken == ["H", "I", "HI"]  # letters once each, word once on Space
    assert tts.shutdown_calls == 1

    sentences = [r["sentence"] for r in ui.renders]
    space_at = sentences.index("HI ")
    assert sentences[space_at - 1] == "HI"
    assert sentences[space_at + 1] == "HI"
    assert sentences[space_at + 2] == ""
    assert sentences[-1] == ""


def test_engine_is_created_inside_main_not_at_import():
    scenario = _Scenario([])
    main = _load_main_with(scenario)
    assert _FakeTTS.instances == []
    scenario.frame(None, key=ord("q"))
    main.main()
    assert len(_FakeTTS.instances) == 1
    assert _FakeTTS.instances[0].shutdown_calls == 1
