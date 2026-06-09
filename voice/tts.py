import asyncio
import tempfile
import threading
import os
import edge_tts
import playsound

DEFAULT_VOICE = "en-US-ChristopherNeural"
DEFAULT_RATE = "+0%"
DEFAULT_PITCH = "+0Hz"

class TTSEngine:

    def __init__(self, voice: str = DEFAULT_VOICE,
                 rate: str = DEFAULT_RATE,
                 pitch: str = DEFAULT_PITCH):
        self.voice = voice
        self.rate = rate
        self.pitch = pitch
        self._stop_event = threading.Event()
        self._speak_thread = None
        self._lock = threading.Lock()

    def speak(self, text: str) -> None:
        if not text or not text.strip():
            return
        
        self.stop()
        self._stop_event.clear()

        self._speak_thread = threading.Thread(
            target=self._speak_worker,
            args=(text,),
            daemon=True
        )
        self._speak_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._speak_thread and self._speak_thread.is_alive():
            self._speak_thread.join(timeout = 1.0)
    
    @property
    def is_speaking(self) -> bool:
        return (self._speak_thread is not None and 
                self._speak_thread.is_alive())
    
    def _speak_worker(self, text: str) -> None:
        if self._stop_event.is_set():
            return
        
        tmp_path = None
        try:
            audio_bytes = asyncio.run(self._generate_audio(text))
            if self._stop_event.is_set():
                return
            
            with tempfile.NamedTemporaryFile(
                suffix=".mp3",
                delete=False
            ) as f:
                f.write(audio_bytes)
                tmp_path = f.name
            
            if not self._stop_event.is_set():
                playsound.playsound(tmp_path, block=True)
        
        except Exception as e:
            print(f"Error in TTS: {e}")

        finally:
            if tmp_path and os.path.exists(tmp_path):
                try: 
                    os.remove(tmp_path)
                except OSError:
                    pass
    
    async def _generate_audio(self, text: str) -> bytes:
        communicate = edge_tts.Communicate(
            text = text,
            voice = self.voice,
            rate = self.rate,
            pitch = self.pitch
        )

        audio_chunks = []
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                audio_chunks.append(chunk["data"])
        
        return b"".join(audio_chunks)

_global_engine: TTSEngine = None

def say(text:str, voice: str = DEFAULT_VOICE)-> None:
    global _global_engine
    if _global_engine is None:
        _global_engine = TTSEngine(voice=voice)
    _global_engine.speak(text)


if __name__ == "__main__":
    import time
 
    tts = TTSEngine()
 
    print("Test 1: basic speech")
    tts.speak("Hello. I am JARVIS, your personal assistant. How may I help you today?")
    time.sleep(6)  # wait for it to finish
 
    print("Test 2: interruption — stopping after 1.5 seconds")
    tts.speak("This is a long sentence that will be interrupted before it finishes playing back to you.")
    time.sleep(1.5)
    tts.stop()
    print("Stopped.")
    time.sleep(0.5)
 
    print("Test 3: rapid successive calls — second should replace first")
    tts.speak("First message, should be cut off.")
    time.sleep(0.3)
    tts.speak("Second message, this one should play fully.")
    time.sleep(5)
 
    print("All tests done.")