import os
import re
import time
import shutil
import subprocess
from pathlib import Path
from typing import Optional

try:
    import pyautogui
    pyautogui.FAILSAFE = True
    pyautogui.PAUSE = 0.05
    PYAUTOGUI_OK = True
except ImportError:
    PYAUTOGUI_OK = False

try:
    import pygetwindow as gw
    PYGETWINDOW_OK = True
except ImportError:
    PYGETWINDOW_OK = False

try:
    import pyperclip
    PYPERCLIP_OK = True
except ImportError:
    PYPERCLIP_OK = False

try:
    import mss 
    MSS_OK = True
except ImportError:
    MSS_OK = False

try:
    import send2trash
    SEND2TRASH_OK = True
except ImportError:
    SEND2TRASH_OK = False

from agents.base_agent import BaseAgent

APP_REGISTRY = {
    # Dev tools
    "vs code":         "code",
    "vscode":          "code",
    "visual studio code": "code",
    "terminal":        "wt",           # Windows Terminal
    "powershell":      "powershell",
    "cmd":             "cmd",
    "git bash":        "bash",
    "postman":         "Postman",
    "docker":          "Docker Desktop",
 
    # Browsers
    "chrome":          "chrome",
    "firefox":         "firefox",
    "edge":            "msedge",
    "brave":           "brave",
    "comet":           "comet",        
 
    # Productivity
    "notion":          "notion",
    "obsidian":        "obsidian",
    "discord":         "discord",
    "slack":           "slack",
    "zoom":            "zoom",
    "teams":           "teams",
 
    # Media
    "spotify":         "spotify",
    "vlc":             "vlc",
    "netflix":        "netflix",
    "youtube":        "youtube",
 
    # System
    "file explorer":   "explorer",
    "task manager":    "taskmgr",
    "calculator":      "calc",
    "notepad":         "notepad",
    "paint":           "mspaint",
    "settings":        "ms-settings:",
}

DEFAULT_CREATE_DIR = Path.home()/"Desktop"
SCREENSHOT_DIR = Path.home() / "Pictures" / "jarvis_screenshots"

class DesktopAgent(BaseAgent):

    @property
    def tools(self) -> list:
        return [
            {
                "name": "open_app",
                "description": "Launch an application by name",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "app_name": {"type": "string",
                                     "description": "App name e.g. 'VS Code', 'Chrome', 'Spotify'"}
                    },
                    "required": ["app_name"]
                }
            },
            {
                "name": "switch_window",
                "description": "Focus an already-open window by partial title match",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "window_name": {"type": "string",
                                        "description": "Partial window title to match"}
                    },
                    "required": ["window_name"]
                }
            },
            {
                "name": "snap_window",
                "description": "Snap the focused window to a screen position",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "position": {"type": "string",
                                     "enum": ["left", "right", "fullscreen", "center"]}
                    },
                    "required": ["position"]
                }
            },
            {
                "name": "hotkey",
                "description": "Press a keyboard shortcut",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "keys": {"type": "string",
                                 "description": "Keys separated by + e.g. 'ctrl+c', 'alt+tab', 'win+d'"}
                    },
                    "required": ["keys"]
                }
            },
            {
                "name": "type_text",
                "description": "Type text at the current cursor position",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "text":       {"type": "string"},
                        "interval_ms": {"type": "integer",
                                        "description": "Delay between keystrokes in ms (default 30)",
                                        "default": 30}
                    },
                    "required": ["text"]
                }
            },
            {
                "name": "screenshot",
                "description": "Capture a screenshot and save it",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "filename": {"type": "string",
                                     "description": "Optional filename (auto-generated if omitted)"}
                    }
                }
            },
            {
                "name": "clipboard_get",
                "description": "Read the current clipboard contents",
                "input_schema": {"type": "object", "properties": {}}
            },
            {
                "name": "clipboard_set",
                "description": "Write text to the clipboard",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "text": {"type": "string"}
                    },
                    "required": ["text"]
                }
            },
            {
                "name": "create_file",
                "description": "Create a new file with optional content",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "filename": {"type": "string",
                                     "description": "Filename with extension e.g. 'notes.txt'"},
                        "folder":   {"type": "string",
                                     "description": "Folder path (defaults to Desktop)"},
                        "content":  {"type": "string",
                                     "description": "Initial file content (optional)"}
                    },
                    "required": ["filename"]
                }
            },
            {
                "name": "create_folder",
                "description": "Create a folder or nested folder path",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string",
                                 "description": "Full or relative path e.g. 'Desktop/my_project/src'"}
                    },
                    "required": ["path"]
                }
            },
            {
                "name": "create_script",
                "description": "Create a script file from a description using Claude",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "description": {"type": "string",
                                        "description": "What the script should do"},
                        "language":    {"type": "string",
                                        "enum": ["python", "cpp", "javascript", "bash"],
                                        "description": "Script language"},
                        "filename":    {"type": "string",
                                        "description": "Filename (auto-generated if omitted)"},
                        "folder":      {"type": "string",
                                        "description": "Where to save it (defaults to Desktop)"}
                    },
                    "required": ["description", "language"]
                }
            },
            {
                "name": "open_file",
                "description": "Open a file with its default application",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"}
                    },
                    "required": ["path"]
                }
            },
            {
                "name": "move_file",
                "description": "Move or rename a file",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "source":      {"type": "string"},
                        "destination": {"type": "string"}
                    },
                    "required": ["source", "destination"]
                }
            },
            {
                "name": "delete_file",
                "description": "Send a file to the recycle bin (recoverable)",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"}
                    },
                    "required": ["path"]
                }
            },
            {
                "name": "list_files",
                "description": "List files in a directory",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "path":    {"type": "string",
                                    "description": "Directory to list (defaults to Desktop)"},
                        "pattern": {"type": "string",
                                    "description": "Glob pattern e.g. '*.py' (optional)"}
                    }
                }
            },
        ]
    
    def run (self, task: str, context: dict) -> str:
        self.log(f"Task: {task}")
        mode = context.get("mode", "work")
        history = context.get("session_history", [])

        system = (
            "You are the desktop automation agent for JARVIS. "
            "Given a task, call the single most appropriate tool. "
            f"Current mode: {mode}. "
            "Be precise about file paths — expand ~ to the user's home directory. "
            "For app names, use common names like 'VS Code', 'Chrome', 'Spotify'."
        )

        context_str = ""
        if history:
            recent = history[-4:]
            context_str = "Recent context:\n" + "\n".join(
                f"{'User' if m['role']=='user' else 'JARVIS'}: {m['content']}"
                for m in recent
            ) + "\n\n"

            prompt = f"{context_str}Task: {task}"
            response = self.ask_claude_with_tools(prompt, system=system)

            if isinstance(response, dict) and "error" in response:
                return self.format_result(False, response["error"])
            
            tool_use = False
            for block in response.content:
                if block.type == "tool_use":
                    tool_use = block
                    break
            
            if not tool_use:
                text_blocks = [b.text for b in response.content if hasattr(b, "text")]
            return " ".join(text_blocks) if text_blocks else "Couldn't determine what to do."
 
        return self._execute_tool(tool_use.name, tool_use.input)
 
    def _execute_tool(self, tool_name: str, inputs: dict) -> str:
        dispatch = {
            "open_app":      self._open_app,
            "switch_window": self._switch_window,
            "snap_window":   self._snap_window,
            "hotkey":        self._hotkey,
            "type_text":     self._type_text,
            "screenshot":    self._screenshot,
            "clipboard_get": self._clipboard_get,
            "clipboard_set": self._clipboard_set,
            "create_file":   self._create_file,
            "create_folder": self._create_folder,
            "create_script": self._create_script,
            "open_file":     self._open_file,
            "move_file":     self._move_file,
            "delete_file":   self._delete_file,
            "list_files":    self._list_files,
        }

        fn = dispatch.get(tool_name)
        if not fn:
            return self.format_result(False, f"Unknown tool: {tool_name}")
        try:
            return fn(**inputs)
        except Exception as e:
            self.log_error(f"{tool_name} error: {e}")
            return self.format_result(False, str(e))
    
    def _open_app(self, app_name: str) -> str:
        name_lower = app_name.lower().strip()
        cmd = APP_REGISTRY.get(name_lower, app_name)
        try:
            # ms-settings: and similar URI schemes need ShellExecute
            if cmd.startswith("ms-"):
                os.startfile(cmd)
            else:
                subprocess.Popen(
                    cmd,
                    shell=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=subprocess.CREATE_NO_WINDOW
                )
            return self.format_result(True, f"Opened {app_name}.")
        except Exception as e:
            return self.format_result(False, f"Couldn't open {app_name}: {e}")
 
    def _switch_window(self, window_name: str) -> str:
        if not PYGETWINDOW_OK:
            return self.format_result(False, "pygetwindow not installed.")
        try:
            windows = gw.getWindowsWithTitle(window_name)
            if not windows:
                # Try partial match
                all_wins = gw.getAllTitles()
                matches = [w for w in all_wins
                           if window_name.lower() in w.lower()]
                if not matches:
                    return self.format_result(
                        False, f"No window found matching '{window_name}'.")
                windows = gw.getWindowsWithTitle(matches[0])
 
            win = windows[0]
            if win.isMinimized:
                win.restore()
            win.activate()
            return self.format_result(True, f"Switched to {win.title}.")
        except Exception as e:
            return self.format_result(False, str(e))
 
    def _snap_window(self, position: str) -> str:
        if not PYAUTOGUI_OK:
            return self.format_result(False, "pyautogui not installed.")
        snap_keys = {
            "left":       ["win", "left"],
            "right":      ["win", "right"],
            "fullscreen": ["win", "up"],
            "center":     ["win", "down"],   # unsnap
        }
        keys = snap_keys.get(position)
        if not keys:
            return self.format_result(False, f"Unknown position: {position}")
        pyautogui.hotkey(*keys)
        return self.format_result(True, f"Window snapped {position}.")
 
    def _hotkey(self, keys: str) -> str:
        if not PYAUTOGUI_OK:
            return self.format_result(False, "pyautogui not installed.")
        # Parse "ctrl+shift+n" → ["ctrl", "shift", "n"]
        key_list = [k.strip() for k in keys.lower().split("+")]
        pyautogui.hotkey(*key_list)
        return self.format_result(True, f"Pressed {keys}.")
 
    def _type_text(self, text: str, interval_ms: int = 30) -> str:
        if not PYAUTOGUI_OK:
            return self.format_result(False, "pyautogui not installed.")
        pyautogui.typewrite(text, interval=interval_ms / 1000)
        return self.format_result(True, f"Typed {len(text)} characters.")
 
    def _screenshot(self, filename: Optional[str] = None) -> str:
        if not MSS_OK:
            return self.format_result(False, "mss not installed.")
        SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
        if not filename:
            from datetime import datetime
            filename = f"screenshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        path = SCREENSHOT_DIR / filename
        with mss.mss() as sct:
            sct.shot(output=str(path))
        return self.format_result(True, f"Screenshot saved to {path}.")
 
    def _clipboard_get(self) -> str:
        if not PYPERCLIP_OK:
            return self.format_result(False, "pyperclip not installed.")
        text = pyperclip.paste()
        return f"Clipboard contains: {text[:200]}" if text else "Clipboard is empty."
 
    def _clipboard_set(self, text: str) -> str:
        if not PYPERCLIP_OK:
            return self.format_result(False, "pyperclip not installed.")
        pyperclip.copy(text)
        return self.format_result(True, f"Copied to clipboard: {text[:60]}...")
 
    def _create_file(self, filename: str,
                     folder: Optional[str] = None,
                     content: Optional[str] = None) -> str:
        base = Path(folder).expanduser() if folder else DEFAULT_CREATE_DIR
        base.mkdir(parents=True, exist_ok=True)
        path = base / filename
        path.write_text(content or "", encoding="utf-8")
        return self.format_result(True, f"Created {path}.")
 
    def _create_folder(self, path: str) -> str:
        p = Path(path).expanduser()
        p.mkdir(parents=True, exist_ok=True)
        return self.format_result(True, f"Created folder {p}.")
 
    def _create_script(self, description: str, language: str,
                        filename: Optional[str] = None,
                        folder: Optional[str] = None) -> str:
        """
        Ask Claude to write the script, save it to disk.
        This is the 'vibecoding' tool — describe what you want, get a file.
        """
        ext_map = {"python": "py", "cpp": "cpp",
                   "javascript": "js", "bash": "sh"}
        ext = ext_map.get(language, language)
 
        if not filename:
            # Generate a filename from the description
            slug = re.sub(r"[^a-z0-9]+", "_",
                          description.lower().strip())[:30]
            filename = f"{slug}.{ext}"
 
        prompt = (
            f"Write a {language} script that does the following:\n"
            f"{description}\n\n"
            f"Return ONLY the code, no explanation, no markdown fences."
        )
        code = self.ask_claude(prompt, max_tokens=2048)
 
        # Strip markdown fences if Claude added them anyway
        code = re.sub(r"^```[a-z]*\n?", "", code, flags=re.MULTILINE)
        code = re.sub(r"```$", "", code, flags=re.MULTILINE).strip()
 
        base = Path(folder).expanduser() if folder else DEFAULT_CREATE_DIR
        base.mkdir(parents=True, exist_ok=True)
        path = base / filename
        path.write_text(code, encoding="utf-8")
        return self.format_result(True, f"Script created at {path}.")
 
    def _open_file(self, path: str) -> str:
        p = Path(path).expanduser()
        if not p.exists():
            return self.format_result(False, f"File not found: {path}")
        os.startfile(str(p))
        return self.format_result(True, f"Opened {p.name}.")
 
    def _move_file(self, source: str, destination: str) -> str:
        src  = Path(source).expanduser()
        dest = Path(destination).expanduser()
        if not src.exists():
            return self.format_result(False, f"Source not found: {source}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dest))
        return self.format_result(True, f"Moved {src.name} to {dest}.")
 
    def _delete_file(self, path: str) -> str:
        """
        Sends to recycle bin — NEVER permanently deletes.
        send2trash is the safety net even if the planner approves this.
        """
        if not SEND2TRASH_OK:
            return self.format_result(False, "send2trash not installed.")
        p = Path(path).expanduser()
        if not p.exists():
            return self.format_result(False, f"Not found: {path}")
        send2trash.send2trash(str(p))
        return self.format_result(True, f"Sent {p.name} to recycle bin.")
 
    def _list_files(self, path: Optional[str] = None,
                    pattern: Optional[str] = None) -> str:
        p = Path(path).expanduser() if path else DEFAULT_CREATE_DIR
        if not p.exists():
            return self.format_result(False, f"Directory not found: {p}")
        files = list(p.glob(pattern or "*"))
        if not files:
            return f"No files found in {p}."
        names = [f.name for f in sorted(files)[:20]]  # cap at 20
        return f"Files in {p.name}: " + ", ".join(names)