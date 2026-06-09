import os
import numpy as np
import openwakeword
import openwakeword.utils as owwutils
from openwakeword.model import Model

DEFAULT_WAKE_WORD = "hey_jarvis"
DEFAULT_THRESHOLD = 0.5
INFERENCE_FRAMEWORK = "onnx"

def _ensure_models_downloaded():
    """Download feature + wake-word models on first run if they are missing."""
    models_dir = os.path.join(os.path.dirname(openwakeword.__file__), "resources", "models")
    embedding_onnx = os.path.join(models_dir, "embedding_model.onnx")
    if not os.path.exists(embedding_onnx):
        print("[WakeWord] First run — downloading openwakeword models...")
        owwutils.download_models()
        print("[WakeWord] Models downloaded.")

class WakeWordDetector:

    def __init__(self,
                 wake_word=DEFAULT_WAKE_WORD,
                 threshold=DEFAULT_THRESHOLD):

        self.wake_word = wake_word
        self.threshold = threshold

        _ensure_models_downloaded()

        print(f"[WakeWord] Loading model: {wake_word}")
        self.model = Model(
            wakeword_models=[wake_word],
            inference_framework=INFERENCE_FRAMEWORK
        )

        # predict() keys use the filename stem, e.g. "hey_jarvis_v0.1", not "hey_jarvis"
        self.model_key = next(
            (k for k in self.model.models.keys() if wake_word in k),
            wake_word
        )
        print(f"[WakeWord] Ready. Threshold: {threshold} (model key: {self.model_key})")

    def detect(self, chunk: np.ndarray) -> bool:
        int16_chunk = (chunk * 32767).astype(np.int16)
        predictions = self.model.predict(int16_chunk)
        raw = predictions.get(self.model_key, 0.0)
        # predict() returns a scalar when the internal buffer hasn't filled yet
        score = raw[-1] if hasattr(raw, "__len__") else float(raw)
        return score >= self.threshold

    def reset(self) -> None:
        self.model.reset()
