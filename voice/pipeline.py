import time
import queue
import threading
import torch
import numpy as np
import sounddevice as sd
from collections import deque
from faster_whisper import WhisperModel
from openwakeword.model import Model as WakeWordModel

SAMPLE_RATE = 16000
CHUNK_DURATION = 0.03
CHUNK_SAMPLES = int(SAMPLE_RATE * CHUNK_DURATION)
RING_BUFFER_SEC = 1.0
RING_BUFFER_SIZE = int(RING_BUFFER_SEC / CHUNK_DURATION)
SILENCE_COOLDOWN = 0.8
SILENCE_CHUNKS = int(SILENCE_COOLDOWN / CHUNK_DURATION)
VAD_THRESHOLD = 0.5
WAKE_WORD = "hey_jarvis"
WAKE_THRESHOLD = 0.5
WHISPER_MODEL = "small"
WHISPER_DEVICE = "cpu"
WHISPER_COMPUTE = "int8" 


def load_silero_vad():
    model, utils = torch.hub.load(
        repo_or_dir="snakers4/silero-vad",
        model="silero_vad",
        force_reload=False,
        onnx=False
    )
    return model

class VoicePipeline:
    def __init__(self, output_queue):
        self.output_queue = output_queue
        self.running  = False
        self._audio_buffer = queue.Queue()
        print("[VoicePipeline] Loading models...")
        self.vad_model = load_silero_vad()
        self.wake_model = WakeWordModel(wakeword_models = [WAKE_WORD], inference_framework="tflite")
        print("[VoicePipeline] Models loaded.")
    
    def _audio_callback(self, indata, frames, time_info, status):
        if status:
            print(f"[VoicePipeline] Sounddevice status: {status}")
            mono = indata[:, 0].copy()
            self._audio_buffer.put(mono)
    
    def _is_speech(self, chunk: np.ndarray) -> bool:
        tensor = torch.from_numpy(chunk).float()
        confidence = self.vad_model(tensor, SAMPLE_RATE).item()
        return confidence >= VAD_THRESHOLD
    
    def _is_wake_word(self, chunk: np.ndarray) -> bool:
        int16_chunk = (chunk * 32767).astype(np.int16)

        prediction = self.wake_model.predict(int16_chunk)
        score = prediction.get(WAKE_WORD, [0])[-1]
        return score >= WAKE_THRESHOLD

    def _transcribe(self, chunks: list) -> dict:
        audio = np.concatenate(chunks)
        audio_duration = len(audio) / SAMPLE_RATE

        segments, info = self.whisper_model.transcribe(
            audio,
            language="en",
            beam_size=5,
            vad_filter=True,
            vad_parameters =dict(
                min_silence_duration_ms = 500
            )
        )

        full_text = ""
        confidence_scores = []
        for segment in segments:
            full_text += segment.text.strip() + " "
            confidence_scores.append(max(0.0, 1.0 + segment.avg_logprob))

        transcipt = full_text.strip()
        avg_confidence = sum(confidence_scores) / len(confidence_scores) if confidence_scores else 0.0

        junk_phrases = {"[blank_audio]", ".", "..", "thank you", "thanks for watching"}
        if not transcipt or transcipt.lower() in junk_phrases:
            return None
        
        return {
            "transcript": transcipt,
            "timestamp": time.time(),
            "confidence": round(avg_confidence, 3),
            "audio_duration": round(audio_duration, 2),
            "source": "voice"
        }
    
    def _processing_loop(self):
        