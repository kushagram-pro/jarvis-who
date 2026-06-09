import numpy as np
from openwakeword.model import Model

DEFAULT_WAKE_WORD = "hey_jarvis"
DEFAULT_THRESHOLD = 0.5
INFERENCE_FRAMEWORK = "tflite"

class WakeWordDetector:

    def __init__(self,
                 wake_word=DEFAULT_WAKE_WORD,
                 threshold=DEFAULT_THRESHOLD):
        
        self.wake_word = wake_word
        self.threshold = threshold

        print(f"[WakeWord] Loading model: {wake_word}")
        self.model = Model(
            wakeword_models = [wake_word],
            inference_framework = INFERENCE_FRAMEWORK
        )
        print(f"[WakeWord] Ready. Threadhold: {threshold}")
    
    def detect(self, chunk: np.ndarray) -> bool:
        int16_chunk = (chunk * 32767).astype(np.int16)
        predictions = self.model.predict(int16_chunk)
        score = predictions.get(self.wake_word, 0.0)[-1]

        return float(score) >= self.threshold
    
    def reset(self)-> None:
        self.model.reset()