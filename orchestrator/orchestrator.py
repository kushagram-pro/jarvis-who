import time
import multiprocessing
from typing import Optional
from orchestrator.intent_parser import IntentParser
from orchestrator.planner import Planner
from voice.tts import TTSEngine

APPROVAL_TIMEOUT_SEC = 10
MAX_SESSION_HISTORY = 20
YES_PHRASES = [
    "yes", "yeah", "yep", "sure", "do it", "go ahead",
    "proceed", "confirm", "okay", "ok", "alright", "fine",
    "haan", "karde", "kar de", "theek hai", "bilkul", "haan karo"
]

NO_PHRASES = [
    "no", "nope", "cancel", "stop", "don't", "abort",
    "nevermind", "negative", "wait", "hold on",
    # Hindi
    "nahi", "na", "ruk", "rukja", "ruk ja", "mat kar", "band kar"
]

class Orchestrator:

    def __init__(self,command_queue: multiprocessing.Queue):
        self.queue = command_queue
        self.running = False

        self.parser = IntentParser()
        self.planner = Planner()
        self.tts = TTSEngine()

        self.session_history = []

        self._state = "IDLE"
        self._pending_plan = None
        self._pending_intent = None
        self._approval_deadline = None

        self._agents = {}

        print("[Orchestrator] Ready.")

    def start(self) -> None:
        self.running = True
        self._load_agents()

        print("[Orchestrator] Listening on queue...")

        while self.running:
            if (self._state == "AWAITING_YES" and
                    time.time() > self._approval_deadline):
                self._cancel_pending("No response — cancelled.")
                continue
 
            try:
                item = self.queue.get(timeout=0.5)
            except Exception:
                continue  
 
            transcript = item.get("transcript", "").strip()
            if not transcript:
                continue
 
            print(f"[Orchestrator] Received: \"{transcript}\"")
 
            if self._state == "AWAITING_YES":
                self._handle_approval_response(transcript)
            else:
                self._handle_new_command(item)
 
    def stop(self) -> None:
        self.running = False

    def _handle_new_command(self, item: dict) -> None:
        transcript = item["transcript"]
        intent = self.parser.parse(transcript, self.session_history)

        if intent.get("parse_error") or not intent["actions"]:
            self.tts.speak("I didn't quite catch that. Could you say it again?")
            return
    
        plan = self.planner.plan(intent)
        if not plan:
            self.tts.speak("I am not sure how to do that.")
            return
        
        overall_risk = self.planner.overall_risk(plan)
        if overall_risk == "low":
            self.tts.speak(f"Sure. {intent['understood_as']}")
            self._execute_plan(plan, intent)

        else:
            confirmation_prompt = self._build_confirmation_prompt(intent, plan, overall_risk)
            self.tts.speak(confirmation_prompt)
 
            # Enter approval state
            self._state             = "AWAITING_YES"
            self._pending_plan      = plan
            self._pending_intent    = intent
            self._approval_deadline = time.time() + APPROVAL_TIMEOUT_SEC

    def _handle_approval_response(self, transcript: str) -> None:
    
        text = transcript.lower().strip()
 
        # Check yes
        if any(phrase in text for phrase in YES_PHRASES):
            self.tts.speak("Okay, doing it.")
            plan   = self._pending_plan
            intent = self._pending_intent
            self._reset_approval_state()
            self._execute_plan(plan, intent)
            return
 
        if any(phrase in text for phrase in NO_PHRASES):
            self._cancel_pending("Got it, cancelled.")
            return
 
        print(f"[Orchestrator] Unrecognised approval response: '{transcript}' — cancelling pending.")
        self.tts.speak("Cancelling that. Let me handle your new request.")
        self._reset_approval_state()
        self._handle_new_command({"transcript": transcript})
 
    def _cancel_pending(self, message: str) -> None:
        self.tts.speak(message)
        self._reset_approval_state()
 
    def _reset_approval_state(self) -> None:
        self._state             = "IDLE"
        self._pending_plan      = None
        self._pending_intent    = None
        self._approval_deadline = None

    def _execute_plan(self, plan: list, intent: dict) -> None:
        
        results        = []
        completed_steps = {}  
        for step in plan:
            if step["depends_on"] is not None:
                dep_result = completed_steps.get(step["depends_on"])
                if dep_result is None:
                    print(f"[Orchestrator] Step {step['order']} skipped — dependency {step['depends_on']} failed.")
                    continue
 
            if step["risk"] == "high":
                self.tts.speak(f"Just to confirm — should I {step['task']}?")
                self._state             = "AWAITING_YES"
                self._pending_plan      = [s for s in plan if s["order"] > step["order"]]
                self._pending_intent    = intent
                self._approval_deadline = time.time() + APPROVAL_TIMEOUT_SEC
                return
 
            result = self._dispatch(step)
            completed_steps[step["order"]] = result
            results.append(result)
 
        summary = self._build_summary(results, intent)
        self.tts.speak(summary)
 
        self._add_to_history("user",      intent["raw"])
        self._add_to_history("assistant", summary)
 
    def _dispatch(self, step: dict) -> dict:
       
        agent_name = step["agent"]
        agent      = self._agents.get(agent_name)
 
        if agent is None:
            print(f"[Orchestrator] No agent registered for '{agent_name}'")
            return {"success": False, "output": f"Agent '{agent_name}' not available.", "step": step}
 
        print(f"[Orchestrator] Dispatching to {agent_name}: {step['task']}")
 
        try:
            context = {
                "session_history": self.session_history,
                "mode":            self._get_active_mode()
            }
            output = agent.run(step["task"], context)
            return {"success": True, "output": output, "step": step}
 
        except Exception as e:
            print(f"[Orchestrator] Agent {agent_name} error: {e}")
            return {"success": False, "output": str(e), "step": step}
 
    def _build_confirmation_prompt(self, intent: dict, plan: list, risk: str) -> str:
        
        risky_steps = [s for s in plan if s["risk"] in ("medium", "high")]
        risky_tasks = ", ".join(s["task"] for s in risky_steps)
 
        if risk == "high":
            return (f"I understood: {intent['understood_as']}. "
                    f"This includes a high-risk action: {risky_tasks}. "
                    f"Should I proceed?")
        else:
            return (f"I understood: {intent['understood_as']}. "
                    f"Should I proceed?")
 
    def _build_summary(self, results: list, intent: dict) -> str:
        if not results:
            return "Done."
 
        failed = [r for r in results if not r["success"]]
        if not failed:
            return "Done."
 
        failed_tasks = ", ".join(r["step"]["task"] for r in failed)
        return f"Done, but I had trouble with: {failed_tasks}."
 
    def _add_to_history(self, role: str, content: str) -> None:
        self.session_history.append({"role": role, "content": content})
        if len(self.session_history) > MAX_SESSION_HISTORY:
            self.session_history = self.session_history[2:]
 
    def _get_active_mode(self) -> str:
        return "work" 
 
    def _load_agents(self) -> None:
        try:
            from agents.desktop_agent     import DesktopAgent
            from agents.research_agent    import ResearchAgent
            from agents.code_agent        import CodeAgent
            from agents.memory_agent      import MemoryAgent
            from agents.integration_agent import IntegrationAgent
            from agents.scheduler_agent   import SchedulerAgent
            from agents.proactive_agent   import ProactiveAgent
 
            self._agents = {
                "desktop":     DesktopAgent(),
                "research":    ResearchAgent(),
                "code":        CodeAgent(),
                "memory":      MemoryAgent(),
                "integration": IntegrationAgent(),
                "scheduler":   SchedulerAgent(),
                "proactive":   ProactiveAgent(),
            }
            print(f"[Orchestrator] Loaded {len(self._agents)} agents.")
 
        except ImportError as e:
            print(f"[Orchestrator] Some agents not yet available: {e}")