import re
from agents.base_agent import BaseAgent

class IntegrationAgent(BaseAgent):

    @property
    def tools(self) -> list:
        return [
            {
                "name": "route_integration",
                "description": "Route a task to the correct integration",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "service": {
                            "type": "string",
                            "enum": ["loom", "github", "google",
                                     "spotify", "discord", "obsidian",
                                     "claude_artifacts"],
                            "description": "Which integration to use"
                        },
                        "action": {"type": "string",
                                   "description": "What to do with this service"}
                    },
                    "required": ["service", "action"]
                }
            }
        ]
    
    def run(self, task: str, context: dict) -> str:
        self.log(f"Task: {task}")
        service = self._quick_route(task)
        if not service:
            response = self.ask_claude_with_tools(
                f"Route this task to the correct integration service: {task}"
            )
            if isinstance(response, dict) and "error" in response:
                return self.format_result(False, response["error"])
 
            tool_use = None
            for block in response.content:
                if block.type == "tool_use":
                    tool_use = block
                    break
 
            if not tool_use:
                return "Couldn't determine which integration to use."
 
            service = tool_use.input.get("service")
            action  = tool_use.input.get("action", task)
        else:
            action = task
 
        return self._delegate(service, action, context)
    
    def _quick_route(self, task: str) -> str:
        t = task.lower()
        if any(w in t for w in ["loom", "recording", "video transcript"]):
            return "loom"
        if any(w in t for w in ["github", "pull request", "pr", "issue", "commit", "repo"]):
            return "github"
        if any(w in t for w in ["calendar", "gmail", "email", "google drive", "meet"]):
            return "google"
        if any(w in t for w in ["spotify", "music", "playlist", "song", "play", "pause", "skip"]):
            return "spotify"
        if any(w in t for w in ["discord", "dm", "server", "channel"]):
            return "discord"
        if any(w in t for w in ["obsidian", "vault", "note", "notes"]):
            return "obsidian"
        if any(w in t for w in ["artifact", "claude artifact"]):
            return "claude_artifacts"
        return None
 
    def _delegate(self, service: str, action: str, context: dict) -> str:
        try:
            if service == "loom":
                from integrations.loom import LoomIntegration
                return LoomIntegration().handle(action, context)
            elif service == "github":
                from integrations.github import GitHubIntegration
                return GitHubIntegration().handle(action, context)
            elif service == "google":
                from integrations.google import GoogleIntegration
                return GoogleIntegration().handle(action, context)
            elif service == "spotify":
                from integrations.spotify import SpotifyIntegration
                return SpotifyIntegration().handle(action, context)
            elif service == "discord":
                from integrations.discord import DiscordIntegration
                return DiscordIntegration().handle(action, context)
            elif service == "obsidian":
                from integrations.obsidian import ObsidianIntegration
                return ObsidianIntegration().handle(action, context)
            elif service == "claude_artifacts":
                from integrations.claude_artifacts import ArtifactsIntegration
                return ArtifactsIntegration().handle(action, context)
            else:
                return self.format_result(False, f"Unknown service: {service}")
        except ImportError:
            return self.format_result(
                False,
                f"{service} integration not yet built. "
                f"Check integrations/{service}.py."
            )
        except Exception as e:
            return self.format_result(False, f"{service} error: {e}")
