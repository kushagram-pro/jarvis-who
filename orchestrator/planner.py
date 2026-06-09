import json
import re
import requests
import yaml
import os
from datetime import datetime
from typing import Optional

OLLAMA_URL   = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "qwen2.5:3b"
UNKNOWNS_LOG = os.path.join(os.path.dirname(__file__), "..", "modes", "risk_table_unknowns.yaml")

RISK_TABLE = [
 
    (r"delet|remov|erase|wipe|format|uninstall",        "high"),
    (r"rm\s|rmdir|del\s",                               "high"),
    (r"overwrite|truncat",                              "high"),
    (r"send email|send message|submit form|post tweet", "high"),
    (r"system command|sudo|admin|registry",             "high"),
    (r"shutdown|restart|hibernate|sleep",               "high"),
    (r"git push|git reset --hard|git force",            "high"),
    (r"drop table|delete from|truncate table",          "high"),
 
    (r"creat.*file|new file|touch ",                    "medium"),
    (r"renam|mov.*file|cut.*file",                      "medium"),
    (r"creat.*folder|mkdir",                            "medium"),
    (r"run script|execute|python |node |npm ",          "medium"),
    (r"install ",                                       "medium"),
    (r"git commit|git merge|git checkout",              "medium"),
    (r"draft email|compose email|write email",          "medium"),
    (r"creat.*event|schedul.*meeting|add.*calendar",    "medium"),
    (r"fill.*form",                                     "medium"),
    (r"download ",                                      "medium"),
    (r"update.*setting|chang.*config",                  "medium"),
    (r"creat.*note|write.*note|add.*obsidian",          "medium"),
 
    (r"open |launch |start ",                           "low"),
    (r"close |quit |exit ",                             "low"),
    (r"switch.*window|focus.*window|minimis|maximis",   "low"),
    (r"search|find|look.*up|google",                    "low"),
    (r"read.*file|view.*file|open.*file",               "low"),
    (r"play music|pause|skip|next song|volume",         "low"),
    (r"screenshot|clipboard",                           "low"),
    (r"scroll|click|type ",                             "low"),
    (r"read.*email|check.*email|list.*email",           "low"),
    (r"read.*calendar|check.*calendar|what.*schedule",  "low"),
    (r"check.*github|list.*pr|show.*issue",             "low"),
    (r"loom.*transcript|get.*transcript",               "low"),
    (r"weather|news|time|date",                         "low"),
    (r"remind me|set.*reminder",                        "low"),
    (r"remember|recall|what.*last",                     "low"),
    (r"summarise|explain|describe|what is",             "low"),
]

class Planner:
 
    def __init__(self,
                 model: str = OLLAMA_MODEL,
                 ollama_url: str = OLLAMA_URL):
        self.model      = model
        self.ollama_url = ollama_url
        self._unknowns  = self._load_unknowns()
 
    def plan(self, intent: dict) -> list:
        actions = intent.get("actions", [])
        if not actions:
            return []
 
        plan = []
        for i, action in enumerate(actions):
            risk       = self._classify_risk(action["task"])
            depends_on = self._infer_dependency(action, plan)
 
            plan.append({
                "agent":      action["agent"],
                "task":       action["task"],
                "risk":       risk,
                "order":      i + 1,
                "depends_on": depends_on
            })
 
        return plan
 
    def overall_risk(self, plan: list) -> str:
        levels = {"low": 0, "medium": 1, "high": 2}
        highest = max(plan, key=lambda s: levels.get(s["risk"], 0))
        return highest["risk"]
 
    def _classify_risk(self, task: str) -> str:
        task_lower = task.lower()
 
        for pattern, risk_level in RISK_TABLE:
            if re.search(pattern, task_lower):
                return risk_level
 
        print(f"[Planner] Unknown action, asking qwen: '{task}'")
        risk = self._classify_with_llm(task)
        self._log_unknown(task, risk)
        return risk
 
    def _classify_with_llm(self, task: str) -> str:
        prompt = f"""Classify the risk level of this computer action for a voice assistant.
 
Action: "{task}"
 
Risk levels:
- low: read-only, reversible, or cosmetic (open app, search, play music)
- medium: creates or modifies files, runs code, changes settings
- high: deletes data, sends messages, system-level, irreversible
 
Return ONLY a JSON object: {{"risk": "low/medium/high", "reason": "<one sentence>"}}"""
 
        try:
            response = requests.post(
                self.ollama_url,
                json={
                    "model":   self.model,
                    "prompt":  prompt,
                    "format":  "json",
                    "stream":  False,
                    "options": {"temperature": 0.0, "num_predict": 60}
                },
                timeout=30
            )
            result = json.loads(response.json()["response"])
            risk   = result.get("risk", "medium").lower()
 
            if risk not in ("low", "medium", "high"):
                risk = "medium"
            return risk
 
        except Exception as e:
            print(f"[Planner] LLM classification error: {e} — defaulting to medium")
            return "medium"

    def _infer_dependency(self, action: dict, plan_so_far: list) -> Optional[int]:
        if not plan_so_far:
            return None
 
        task_lower = action["task"].lower()
 
        is_file_op = re.search(r"file|document|folder|window", task_lower)
        if is_file_op and action["agent"] == "desktop":
            for prev in reversed(plan_so_far):
                if prev["agent"] == "desktop" and re.search(r"open|launch", prev["task"].lower()):
                    return prev["order"]
 
        if action["agent"] == "memory" and re.search(r"store|save|remember", task_lower):
            for prev in reversed(plan_so_far):
                if prev["agent"] == "research":
                    return prev["order"]
 
        return None
 
    def _load_unknowns(self) -> list:
        """Load existing unknowns log, or return empty list."""
        if os.path.exists(UNKNOWNS_LOG):
            with open(UNKNOWNS_LOG, "r") as f:
                return yaml.safe_load(f) or []
        return []
 
    def _log_unknown(self, task: str, classified_as: str) -> None:
        """
        Log an unknown action to risk_table_unknowns.yaml.
        If the same task has been seen before, increment its counter.
        This lets you review which actions appear often and add them
        to the rule table manually.
        """
        for entry in self._unknowns:
            if entry["action"].lower() == task.lower():
                entry["seen"] += 1
                entry["last_seen"] = datetime.now().isoformat()
                self._save_unknowns()
                return
 
        self._unknowns.append({
            "action":         task,
            "classified_as":  classified_as,
            "seen":           1,
            "first_seen":     datetime.now().isoformat(),
            "last_seen":      datetime.now().isoformat(),
            "added_to_table": False
        })
        self._save_unknowns()
        print(f"[Planner] Logged unknown action: '{task}' -> {classified_as}")
 
    def _save_unknowns(self) -> None:
        os.makedirs(os.path.dirname(UNKNOWNS_LOG), exist_ok=True)
        with open(UNKNOWNS_LOG, "w") as f:
            yaml.dump(self._unknowns, f, default_flow_style=False)
 
 
if __name__ == "__main__":
    planner = Planner()
 
    test_intents = [
        {
            "actions": [
                {"agent": "desktop",     "task": "open VS Code"},
                {"agent": "desktop",     "task": "create new python file"},
                {"agent": "integration", "task": "play lofi music on Spotify"}
            ]
        },
        {
            "actions": [
                {"agent": "desktop", "task": "delete all files in Downloads folder"}
            ]
        },
        {
            "actions": [
                {"agent": "research", "task": "find information about binary search trees"},
                {"agent": "memory",   "task": "store the research results"}
            ]
        },
        {
            "actions": [
                {"agent": "desktop", "task": "format the external hard drive"}
            ]
        }
    ]
 
    for intent in test_intents:
        print(f"\nActions: {[a['task'] for a in intent['actions']]}")
        plan = planner.plan(intent)
        for step in plan:
            dep = f"after step {step['depends_on']}" if step['depends_on'] else "no dependency"
            print(f"  Step {step['order']}: [{step['risk'].upper()}] {step['task']} ({dep})")
        print(f"  Overall risk: {planner.overall_risk(plan)}")