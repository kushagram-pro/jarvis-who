import json
import requests
from typing import Optional

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "qwen2.5:3b"
KNOWN_AGENTS = [
    "desktop",
    "research",
    "code",
    "memory",
    "integration",
    "scheduler",
    "proactive"
]

SYSTEM_PROMPT = f"""You are an intent parser for a voice assistant called JARVIS.
Your job is to parse a voice command and return a structured JSON object.
 
Available agents: {', '.join(KNOWN_AGENTS)}
 
Agent responsibilities:
- desktop: open/close/switch apps, mouse clicks, keyboard shortcuts, window management
- research: web search, read URLs, summarise documents, answer questions
- code: read/write/edit files, run terminal commands, git operations
- memory: store or recall information from past sessions
- integration: Loom transcripts, GitHub PRs, Google Calendar/Gmail, Spotify, Discord, Obsidian
- scheduler: create recurring or one-time scheduled tasks
- proactive: set up event-based alerts and monitors
 
Return ONLY a valid JSON object with exactly these fields:
{{
  "raw": "<the original transcript unchanged>",
  "understood_as": "<one clear sentence describing what you understood>",
  "actions": [
    {{"agent": "<agent name from list>", "task": "<specific task description>"}}
  ],
  "confidence": <float 0.0 to 1.0>,
  "needs_clarification": <true if the command is genuinely ambiguous, else false>
}}
 
Rules:
- actions is always a list, even for single-action commands
- confidence below 0.6 should set needs_clarification to true
- never invent agent names outside the provided list
- no markdown, no explanation, no preamble — JSON object only
"""

class IntentParser:

    def __init__(self,
                 model: str = OLLAMA_MODEL,
                 ollama_url: str = OLLAMA_URL):
        self.model = model
        self.ollama_url = ollama_url
    
    def parse(self, transcript: str,
              session_history: Optional[str] = None) -> dict:
        
        if not transcript or not transcript.strip():
            return self._fallback(transcript, "empty transcript")
        
        prompt = self._build_prompt(transcript, session_history)

        try:
            raw_json = self._call_ollama(prompt)
            intent = self._validate(raw_json, transcript)
            return intent
        
        except requests.exceptions.ConnectionError:
            print("[IntentParser] Error: Could not connect to Ollama API.")

            return self._fallback(transcript, "Ollama connection error")
        
        except Exception as e:
            print(f"[IntentParser] Error: {e}")

            return self._fallback(transcript, str(e))
    
    def _build_prompt(self, transcript: str,
                      session_history: Optional[list]) -> str:
        
        context_block = ""

        if session_history:
            recent = session_history[-8:]  # last 4 exchanges
            context_lines = []
            for msg in recent:
                role    = "User" if msg["role"] == "user" else "JARVIS"
                content = msg["content"]
                context_lines.append(f"{role}: {content}")
            if context_lines:
                context_block = (
                    "Recent conversation context (for resolving references):\n"
                    + "\n".join(context_lines)
                    + "\n\n"
                )
 
        return (
            f"{SYSTEM_PROMPT}\n\n"
            f"{context_block}"
            f"Voice command to parse: \"{transcript}\""
        )
    
    def _call_ollama(self, prompt: str) -> str:
        response = requests.post(
            self.ollama_url,
            json={"model": self.model, 
                  "prompt": prompt,
                  "format": "json",
                  "stream": False,
                  "options": {
                      "temperature": 0.1,
                      "num_predict": 300,
                    }
                  },
            timeout=30
        )
        response.raise_for_status()
        return json.loads(response.json()["response"])
    
    def _validate(self, raw: dict, transcript: str) -> dict:
        actions = raw.get("actions", [])
        clean_actions = []
        for action in actions:
            agent = action.get("agent", "desktop")
            task  = action.get("task", "")
 
            if agent not in KNOWN_AGENTS:
                print(f"[IntentParser] Unknown agent '{agent}' — defaulting to 'desktop'")
                agent = "desktop"
 
            if task:
                clean_actions.append({"agent": agent, "task": task})
 
        if not clean_actions:
            return self._fallback(transcript, "no_valid_actions")
 
        confidence = float(raw.get("confidence", 0.5))
        needs_clarification = bool(raw.get("needs_clarification", confidence < 0.6))
 
        return {
            "raw":                 transcript,
            "understood_as":       raw.get("understood_as", transcript),
            "actions":             clean_actions,
            "confidence":          round(confidence, 2),
            "needs_clarification": needs_clarification,
            "parse_error":         None
        }
    
    def _fallback(self, transcript: str, reason: str) -> dict:

        return {
            "raw":                 transcript or "",
            "understood_as":       transcript or "",
            "actions":             [],
            "confidence":          0.0,
            "needs_clarification": True,
            "parse_error":         reason
        }
    
if __name__ == "__main__":
    parser = IntentParser()
 
    test_commands = [
        "open vs code and play some lofi music",
        "find my resume and open it",
        "create a new python file called main in the desktop folder",
        "what did I work on yesterday",
        "ruk",  # Hindi — should parse as unclear or map to cancel
        "schedule a reminder for my DSA practice at 6pm every day",
    ]
 
    for cmd in test_commands:
        print(f"\nInput:  \"{cmd}\"")
        result = parser.parse(cmd)
        print(f"Understood as: {result['understood_as']}")
        print(f"Actions: {result['actions']}")
        print(f"Confidence: {result['confidence']}")
        print(f"Needs clarification: {result['needs_clarification']}")