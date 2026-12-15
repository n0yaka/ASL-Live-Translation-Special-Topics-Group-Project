"""Text, audio and QA layer for the ASL alphabet translator.

Deliberately dependency-free with respect to the rest of the project: nothing in
this package imports OpenCV, the model runtime or any GUI framework, so it can be
imported from a Tkinter/PyQt callback, a pytest run or a plain CLI script.

Public API::

    from text_audio import WordBuilder, TTSEngine, SpeechController, BenchmarkLogger

``SpeechController`` wires the first two together and speaks every completed
word automatically (camera feed or typed input); the GUI should use it instead
of calling ``tts.speak`` itself.
"""

from __future__ import annotations

from .speech_controller import SpeechController, TypingSession
from .tts_engine import TTSEngine
from .word_builder import WordBuilder, WordBuilderConfig

__all__ = ["TTSEngine", "WordBuilder", "WordBuilderConfig", "SpeechController", "TypingSession"]
__version__ = "0.2.0"
