import time
import queue
import threading
import numpy as np
import sounddevice as sd
from collections import deque
from faster_whisper import WhisperModel
from voice.wake_word import WakeWordDetector

SAMPLE_RATE      = 16000
# Silero VAD requires exactly 256, 512, or 768 samples at 16 kHz
CHUNK_SAMPLES    = 512
CHUNK_DURATION   = CHUNK_SAMPLES / SAMPLE_RATE          # 0.032 s
RING_BUFFER_SEC  = 1.0
RING_BUFFER_SIZE = int(RING_BUFFER_SEC  / CHUNK_DURATION)
SILENCE_COOLDOWN = 0.8
SILENCE_CHUNKS   = int(SILENCE_COOLDOWN / CHUNK_DURATION)
VAD_THRESHOLD    = 0.5 
WAKE_WORD        = "hey_jarvis"
WAKE_THRESHOLD   = 0.5 
WHISPER_MODEL    = "small"
WHISPER_DEVICE   = "cpu"
WHISPER_COMPUTE  = "int8" 

def load_silero_vad():
    import torch
    model, utils = torch.hub.load(
        repo_or_dir="snakers4/silero-vad",
        model="silero_vad",
        force_reload=False,
        onnx=False,
        trust_repo=True
    )
    return model

class VoicePipeline:
 
    def __init__(self, output_queue):
        self.output_queue = output_queue
        self.running      = False
        self._audio_buffer = queue.Queue()
 
        print("[VoicePipeline] Loading models...")
        self.vad_model      = load_silero_vad()
        self.wake_detector  = WakeWordDetector(wake_word=WAKE_WORD, threshold=WAKE_THRESHOLD)
        self.whisper_model  = WhisperModel(WHISPER_MODEL, device=WHISPER_DEVICE, compute_type=WHISPER_COMPUTE)
        print("[VoicePipeline] Models loaded. Ready.")

    def _audio_callback(self, indata, frames, time_info, status):
        
        if status:
            print(f"[VoicePipeline] Sounddevice status: {status}")
 
        mono = indata[:, 0].copy() 
        self._audio_buffer.put(mono)
 
    def _is_speech(self, chunk: np.ndarray) -> bool:

        import torch
        tensor = torch.from_numpy(chunk).float()
        confidence = self.vad_model(tensor, SAMPLE_RATE).item()
        return confidence >= VAD_THRESHOLD
 
    def _is_wake_word(self, chunk: np.ndarray) -> bool:
       
        detected = self.wake_detector.detect(chunk)
        if detected:
            self.wake_detector.reset()  
        return detected
 
    def _transcribe(self, chunks: list) -> dict:
       
        audio = np.concatenate(chunks)  
        audio_duration = len(audio) / SAMPLE_RATE
 
        segments, info = self.whisper_model.transcribe(
            audio,
            language="en",         
            beam_size=5,
            vad_filter=True, 
            vad_parameters=dict(
                min_silence_duration_ms=500
            )
        )
 
        full_text = ""
        confidence_scores = []
        for segment in segments:
            full_text += segment.text.strip() + " "
            confidence_scores.append(max(0.0, 1.0 + segment.avg_logprob))
 
        transcript = full_text.strip()
        avg_confidence = sum(confidence_scores) / len(confidence_scores) if confidence_scores else 0.0
 
        junk_phrases = {"[blank_audio]", ".", "..", "thank you", "thanks for watching"}
        if not transcript or transcript.lower() in junk_phrases:
            return None
 
        return {
            "transcript":     transcript,
            "timestamp":      time.time(),
            "confidence":     round(avg_confidence, 3),
            "audio_duration": round(audio_duration, 2),
            "source":         "voice"
        }
 
    def _processing_loop(self):
        ring_buffer = deque(maxlen=RING_BUFFER_SIZE)
 
        recording    = []      
        is_recording = False   
        silence_count = 0     
 
        print("[VoicePipeline] Listening for wake word...")
 
        while self.running:
          
            try:
                chunk = self._audio_buffer.get(timeout=1.0)
            except queue.Empty:
                continue
 
            if not is_recording:
                ring_buffer.append(chunk)
 
                if self._is_wake_word(chunk):
                    print("[VoicePipeline] Wake word detected! Recording...")
                    is_recording  = True
                    silence_count = 0
                    recording = list(ring_buffer)
 
            else:
                recording.append(chunk)
 
                if self._is_speech(chunk):
                    silence_count = 0   
                else:
                    silence_count += 1
 
                    if silence_count >= SILENCE_CHUNKS:
                        print(f"[VoicePipeline] Utterance complete ({len(recording)} chunks). Transcribing...")
 
                        chunks_copy = recording.copy()
                        threading.Thread(
                            target=self._transcribe_and_queue,
                            args=(chunks_copy,),
                            daemon=True
                        ).start()
 
                        recording     = []
                        is_recording  = False
                        silence_count = 0
                        ring_buffer.clear()
 
                        print("[VoicePipeline] Listening for wake word...")
 
    def _transcribe_and_queue(self, chunks: list):
        
        result = self._transcribe(chunks)
        if result:
            print(f"[VoicePipeline] → Queue: \"{result['transcript']}\" (conf: {result['confidence']})")
            self.output_queue.put(result)
        else:
            print("[VoicePipeline] Transcription empty or junk — discarded.")
 
    def start(self):
        
        self.running = True
 
        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=CHUNK_SAMPLES,
            callback=self._audio_callback
        ):
            self._processing_loop()
 
    def stop(self):
        """Signal the processing loop to exit cleanly."""
        self.running = False
 
 
if __name__ == "__main__":
    import multiprocessing
 
    # A real Queue for testing — normally main.py creates this
    test_queue = multiprocessing.Queue()
 
    def queue_printer():
        """Reads from the queue and prints — simulates the orchestrator."""
        while True:
            item = test_queue.get()
            print(f"\n{'='*50}")
            print(f"  TRANSCRIPT : {item['transcript']}")
            print(f"  CONFIDENCE : {item['confidence']}")
            print(f"  DURATION   : {item['audio_duration']}s")
            print(f"  TIMESTAMP  : {item['timestamp']}")
            print(f"{'='*50}\n")
 
    # Start the queue printer in a background thread
    printer_thread = threading.Thread(target=queue_printer, daemon=True)
    printer_thread.start()
 
    # Start the pipeline (blocks here)
    pipeline = VoicePipeline(output_queue=test_queue)
    try:
        pipeline.start()
    except KeyboardInterrupt:
        pipeline.stop()
        print("\n[VoicePipeline] Stopped.")
 