import time
import threading
import multiprocessing
from pathlib import Path
from typing import Optional, Callable
 
from agents.base_agent import BaseAgent

BATTERY_CHECK_INTERVAL  = 60    # seconds
FILE_WATCH_INTERVAL     = 10    # seconds
FOCUS_REMINDER_MINUTES  = 25    # Pomodoro default
 
# Battery threshold — speak alert below this %
BATTERY_ALERT_THRESHOLD = 20

class ProactiveAgent(BaseAgent):
 
    def __init__(self,
                 output_queue: Optional[multiprocessing.Queue] = None,
                 tts_speak:    Optional[Callable[[str], None]] = None):
        
        super().__init__()
        self.queue     = output_queue
        self._speak    = tts_speak
        self._running  = False
        self._threads  = []

        self._last_battery_alert = 0    
        self._watched_files: dict = {}    
        self._focus_start: float  = 0  

    @property
    def tools(self) -> list:
        return [
            {
                "name": "watch_file",
                "description": "Start watching a file for changes",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "path":    {"type": "string"},
                        "message": {"type": "string",
                                    "description": "What to say when the file changes"}
                    },
                    "required": ["path"]
                }
            },
            {
                "name": "unwatch_file",
                "description": "Stop watching a file",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"}
                    },
                    "required": ["path"]
                }
            },
            {
                "name": "start_focus_timer",
                "description": "Start a Pomodoro focus timer with break reminders",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "minutes": {"type": "integer",
                                    "description": "Focus duration in minutes",
                                    "default": 25}
                    }
                }
            },
        ]
    
    def run(self, task: str, context: dict) -> str:
        self.log(f"Task: {task}")
 
        response = self.ask_claude_with_tools(task)
        if isinstance(response, dict) and "error" in response:
            return self.format_result(False, response["error"])
 
        tool_use = None
        for block in response.content:
            if block.type == "tool_use":
                tool_use = block
                break
 
        if not tool_use:
            return "Couldn't determine proactive action."
        return self._execute_tool(tool_use.name, tool_use.input)
    
    def _execute_tool(self, tool_name: str, inputs: dict) -> str:
        dispatch = {
            "watch_file":        self._watch_file,
            "unwatch_file":      self._unwatch_file,
            "start_focus_timer": self._start_focus_timer,
        }
        fn = dispatch.get(tool_name)
        if not fn:
            return self.format_result(False, f"Unknown tool: {tool_name}")
        try:
            return fn(**inputs)
        except Exception as e:
            return self.format_result(False, str(e))
    
    def start(self) -> None:
        """Start all background monitor threads."""
        self._running = True
 
        monitors = [
            ("battery_monitor",  self._battery_monitor),
            ("file_monitor",     self._file_monitor),
        ]
 
        for name, fn in monitors:
            t = threading.Thread(target=fn, name=name, daemon=True)
            t.start()
            self._threads.append(t)
            self.log(f"Monitor started: {name}")
 
    def stop(self) -> None:
        """Signal all monitors to stop."""
        self._running = False

    def _battery_monitor(self) -> None:
        try:
            import psutil
        except ImportError:
            self.log("psutil not installed — battery monitor disabled.")
            return
 
        while self._running:
            try:
                battery = psutil.sensors_battery()
                if battery and not battery.power_plugged:
                    pct = battery.percent
                    if (pct <= BATTERY_ALERT_THRESHOLD and
                            time.time() - self._last_battery_alert > 600):
                        self._alert(
                            f"Battery at {int(pct)} percent. "
                            f"You might want to plug in."
                        )
                        self._last_battery_alert = time.time()
            except Exception:
                pass
            time.sleep(BATTERY_CHECK_INTERVAL)
 
    def _file_monitor(self) -> None:
        while self._running:
            for path_str, state in list(self._watched_files.items()):
                p = Path(path_str)
                try:
                    if p.exists():
                        mtime = p.stat().st_mtime
                        if mtime != state["last_modified"]:
                            self._watched_files[path_str]["last_modified"] = mtime
                            msg = state.get("message") or f"{p.name} has changed."
                            self._alert(msg)
                except Exception:
                    pass
            time.sleep(FILE_WATCH_INTERVAL)
 
    def _watch_file(self, path: str,
                     message: Optional[str] = None) -> str:
        p = Path(path).expanduser()
        if not p.exists():
            return self.format_result(False, f"File not found: {path}")
        self._watched_files[str(p)] = {
            "last_modified": p.stat().st_mtime,
            "message":       message
        }
        return self.format_result(True, f"Watching {p.name} for changes.")
 
    def _unwatch_file(self, path: str) -> str:
        p = str(Path(path).expanduser())
        if p in self._watched_files:
            del self._watched_files[p]
            return self.format_result(True, f"Stopped watching {Path(path).name}.")
        return self.format_result(False, "File not being watched.")
 
    def _start_focus_timer(self, minutes: int = FOCUS_REMINDER_MINUTES) -> str:
        def _timer():
            time.sleep(minutes * 60)
            if self._running:
                self._alert(
                    f"You've been focused for {minutes} minutes. "
                    f"Time for a 5 minute break."
                )
 
        t = threading.Thread(target=_timer, daemon=True)
        t.start()
        return self.format_result(
            True,
            f"Focus timer started. I'll remind you in {minutes} minutes."
        )
 
    def _alert(self, message: str) -> None:
        self.log(f"Alert: {message}")
        if self._speak:
            self._speak(message)
        elif self.queue:
            self.queue.put({
                "transcript":     message,
                "timestamp":      time.time(),
                "confidence":     1.0,
                "audio_duration": 0.0,
                "source":         "proactive"
            })
 