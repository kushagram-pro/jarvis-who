# agents/scheduler_agent.py
#
# SINGLE RESPONSIBILITY: Schedule tasks that run automatically.
# "Remind me to do DSA at 6pm every day"
# "Run my backup script every Sunday at 2am"
#
# Uses APScheduler — lightweight, no server needed.
# Jobs survive restarts — persisted to modes/scheduled_jobs.yaml

import yaml
import uuid
import multiprocessing
from pathlib import Path
from typing import Optional

try:
    from apscheduler.schedulers.background import BackgroundScheduler
    from apscheduler.triggers.cron import CronTrigger
    APSCHEDULER_OK = True
except ImportError:
    APSCHEDULER_OK = False

from agents.base_agent import BaseAgent

JOBS_FILE = "modes/scheduled_jobs.yaml"


class SchedulerAgent(BaseAgent):

    def __init__(self, output_queue: Optional[multiprocessing.Queue] = None):
        """
        output_queue: the shared Queue from main.py.
        When a scheduled job fires, it puts a command on this queue —
        the orchestrator picks it up and executes it just like a voice command.
        """
        super().__init__()
        self.queue     = output_queue
        self._scheduler = None
        self._jobs      = self._load_jobs()

        if APSCHEDULER_OK:
            self._scheduler = BackgroundScheduler()
            self._restore_jobs()
            self._scheduler.start()
            self.log(f"Scheduler started with {len(self._jobs)} jobs.")

    @property
    def tools(self) -> list:
        return [
            {
                "name": "schedule_task",
                "description": "Schedule a recurring or one-time task",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "task":        {"type": "string",
                                        "description": "What to do when the schedule fires"},
                        "schedule":    {"type": "string",
                                        "description": "Natural language: 'every day at 6pm', 'every Monday at 9am', 'in 30 minutes'"},
                        "label":       {"type": "string",
                                        "description": "Human-readable name for this job"}
                    },
                    "required": ["task", "schedule"]
                }
            },
            {
                "name": "cancel_job",
                "description": "Cancel a scheduled job by ID or label",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "job_id": {"type": "string"}
                    },
                    "required": ["job_id"]
                }
            },
            {
                "name": "list_jobs",
                "description": "List all scheduled jobs",
                "input_schema": {"type": "object", "properties": {}}
            },
        ]

    def run(self, task: str, context: dict) -> str:
        self.log(f"Task: {task}")
        if not APSCHEDULER_OK:
            return self.format_result(False, "APScheduler not installed.")

        response = self.ask_claude_with_tools(task)
        if isinstance(response, dict) and "error" in response:
            return self.format_result(False, response["error"])

        tool_use = None
        for block in response.content:
            if block.type == "tool_use":
                tool_use = block
                break

        if not tool_use:
            return "Couldn't determine scheduling operation."
        return self._execute_tool(tool_use.name, tool_use.input)

    def _execute_tool(self, tool_name: str, inputs: dict) -> str:
        dispatch = {
            "schedule_task": self._schedule_task,
            "cancel_job":    self._cancel_job,
            "list_jobs":     self._list_jobs,
        }
        fn = dispatch.get(tool_name)
        if not fn:
            return self.format_result(False, f"Unknown tool: {tool_name}")
        try:
            return fn(**inputs)
        except Exception as e:
            return self.format_result(False, str(e))

    def _schedule_task(self, task: str, schedule: str,
                        label: Optional[str] = None) -> str:
        """
        Convert natural language schedule → CronTrigger using Claude,
        then register with APScheduler.
        """
        # Ask Claude to parse the schedule into cron fields
        prompt = (
            f"Convert this schedule to cron fields (JSON only, no explanation):\n"
            f"Schedule: '{schedule}'\n\n"
            f"Return: {{\"minute\": \"...\", \"hour\": \"...\", "
            f"\"day\": \"*\", \"month\": \"*\", \"day_of_week\": \"*\"}}\n"
            f"Use '*' for unspecified fields. For 'every day at 6pm': "
            f"{{\"minute\": \"0\", \"hour\": \"18\", \"day\": \"*\", "
            f"\"month\": \"*\", \"day_of_week\": \"*\"}}"
        )
        import json
        cron_str = self.ask_claude(prompt, max_tokens=150)
        cron_str = cron_str.replace("```json", "").replace("```", "").strip()
        try:
            cron = json.loads(cron_str)
        except Exception:
            return self.format_result(False, f"Couldn't parse schedule: {schedule}")

        job_id = str(uuid.uuid4())[:8]
        trigger = CronTrigger(
            minute=cron.get("minute", "*"),
            hour=cron.get("hour", "*"),
            day=cron.get("day", "*"),
            month=cron.get("month", "*"),
            day_of_week=cron.get("day_of_week", "*"),
        )

        self._scheduler.add_job(
            func=self._fire_job,
            trigger=trigger,
            args=[task, job_id],
            id=job_id
        )

        # Persist
        self._jobs[job_id] = {
            "id":       job_id,
            "task":     task,
            "schedule": schedule,
            "label":    label or task[:40],
            "cron":     cron,
            "active":   True
        }
        self._save_jobs()
        return self.format_result(
            True, f"Scheduled '{label or task[:40]}' — {schedule}. Job ID: {job_id}")

    def _cancel_job(self, job_id: str) -> str:
        # Match by ID or label
        matched_id = job_id
        if job_id not in self._jobs:
            for jid, job in self._jobs.items():
                if job.get("label", "").lower() == job_id.lower():
                    matched_id = jid
                    break

        if matched_id not in self._jobs:
            return self.format_result(False, f"Job '{job_id}' not found.")

        try:
            self._scheduler.remove_job(matched_id)
        except Exception:
            pass

        label = self._jobs[matched_id].get("label", matched_id)
        del self._jobs[matched_id]
        self._save_jobs()
        return self.format_result(True, f"Cancelled job: {label}")

    def _list_jobs(self) -> str:
        if not self._jobs:
            return "No scheduled jobs."
        lines = []
        for job in self._jobs.values():
            lines.append(
                f"• [{job['id']}] {job['label']} — {job['schedule']}"
            )
        return "Scheduled jobs:\n" + "\n".join(lines)

    def _fire_job(self, task: str, job_id: str) -> None:
        """Called by APScheduler when a job fires. Puts task on Queue."""
        import time
        self.log(f"Job fired: {task}")
        if self.queue:
            self.queue.put({
                "transcript":     task,
                "timestamp":      time.time(),
                "confidence":     1.0,
                "audio_duration": 0.0,
                "source":         "scheduler",
                "job_id":         job_id
            })

    def _load_jobs(self) -> dict:
        p = Path(JOBS_FILE)
        if p.exists():
            with open(p) as f:
                return yaml.safe_load(f) or {}
        return {}

    def _save_jobs(self) -> None:
        p = Path(JOBS_FILE)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w") as f:
            yaml.dump(self._jobs, f)

    def _restore_jobs(self) -> None:
        """Re-register persisted jobs with APScheduler on startup."""
        for job_id, job in self._jobs.items():
            try:
                cron = job.get("cron", {})
                trigger = CronTrigger(
                    minute=cron.get("minute", "*"),
                    hour=cron.get("hour", "*"),
                    day=cron.get("day", "*"),
                    month=cron.get("month", "*"),
                    day_of_week=cron.get("day_of_week", "*"),
                )
                self._scheduler.add_job(
                    func=self._fire_job,
                    trigger=trigger,
                    args=[job["task"], job_id],
                    id=job_id
                )
            except Exception as e:
                self.log_error(f"Failed to restore job {job_id}: {e}")