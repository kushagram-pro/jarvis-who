import os
import json
import logging
from abc import ABC, abstractmethod
from typing import Optional

try:
    import anthropic
    _claude_client = anthropic.Anthropic()
except Exception:
    _claude_client = None
    CLAUDE_AVAILABLE = False

CLAUDE_MODEL = "claude-sonnet-4-20250514"

SAFE_COMMAND_PREFIXES = [
    "python ",   "python3 ",
    "py ",
    "g++ ",      "gcc ",
    "git status","git log",  "git diff", "git branch",
    "echo ",     "cat ",     "type ",
    "ls ",       "dir ",     "pwd",      "cd ",
    "pip list",  "pip show",
    "node -v",   "npm -v",
    "where ",    "which ",
]
 
BLOCKED_COMMANDS = [
    "rm ", "rmdir", "del ", "format", "mkfs",
    "shutdown", "restart", "reboot",
    ":(){:|:&};:", "sudo rm", "rd /s",
]

class BaseAgent(ABC):

    def __init__(self):
        self.logger = logging.getLogger(self.__class__.__name__)
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter(
                f"[%(name)s] %(message)s"
            ))
            self.logger.addHandler(handler)
            self.logger.setLevel(logging.INFO)
    
    @abstractmethod
    def run(self, task: str, context: dict) -> str:
        raise NotImplementedError
    
    @property
    @abstractmethod
    def tools(self) -> list:
        raise NotImplementedError
    
    def ask_claude(self, prompt: str,
                   system: Optional[str] = None,
                   max_tokens: int = 1024) -> str:
        if not CLAUDE_AVAILABLE:
            raise RuntimeError("Claude client is not available.")
        
        try:
            messages = [{"role": "user", "content": prompt}]
            kwargs = {
                "model": CLAUDE_MODEL,
                "messages": messages,
                "max_tokens": max_tokens,
            }
            if system:
                kwargs["system"] = system
            
            response = _claude_client.messages.create(**kwargs)
            return response.content[0].text
        
        except anthropic.AuthenticationError:
            return ("Claude auth failed. Run 'claude auth login' in terminal "
                    "to link your Claude Code account.")
        except anthropic.RateLimitError:
            return "Claude rate limit hit — try again in a moment."
        except Exception as e:
            self.logger.error(f"Claude SDK error: {e}")
            return f"Claude error: {str(e)}"
 
    def ask_claude_with_tools(self, prompt: str,
                               system: Optional[str] = None,
                               max_tokens: int = 2048) -> dict:

        if not CLAUDE_AVAILABLE:
            return {"error": "Claude SDK not available"}
 
        try:
            messages = [{"role": "user", "content": prompt}]
            kwargs = {
                "model":      CLAUDE_MODEL,
                "max_tokens": max_tokens,
                "messages":   messages,
                "tools":      self.tools,
            }
            if system:
                kwargs["system"] = system
 
            response = _claude_client.messages.create(**kwargs)
            return response
 
        except Exception as e:
            self.logger.error(f"Claude tool call error: {e}")
            return {"error": str(e)}
 
    def is_safe_command(self, command: str) -> bool:
        cmd_lower = command.strip().lower()
 
        for blocked in BLOCKED_COMMANDS:
            if blocked in cmd_lower:
                self.logger.warning(f"Blocked command attempted: {command}")
                return False
 
        for safe in SAFE_COMMAND_PREFIXES:
            if cmd_lower.startswith(safe.lower()):
                return True
 
        return False
 
    def format_result(self, success: bool, message: str,
                      data: Optional[dict] = None) -> str:
       
        prefix = "Done." if success else "Failed."
        result = f"{prefix} {message}"
        if data:
            extras = ", ".join(f"{k}: {v}" for k, v in data.items())
            result += f" ({extras})"
        return result
 
    def log(self, message: str) -> None:
        """Shortcut for info logging."""
        self.logger.info(message)
 
    def log_error(self, message: str) -> None:
        """Shortcut for error logging."""
        self.logger.error(message)
 