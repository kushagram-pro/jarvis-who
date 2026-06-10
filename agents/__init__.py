# agents/__init__.py
from agents.base_agent        import BaseAgent
from agents.desktop_agent     import DesktopAgent
from agents.research_agent    import ResearchAgent
from agents.code_agent        import CodeAgent
from agents.memory_agent      import MemoryAgent
from agents.integration_agent import IntegrationAgent
from agents.scheduler_agent   import SchedulerAgent
from agents.proactive_agent   import ProactiveAgent

__all__ = [
    "BaseAgent",
    "DesktopAgent",
    "ResearchAgent",
    "CodeAgent",
    "MemoryAgent",
    "IntegrationAgent",
    "SchedulerAgent",
    "ProactiveAgent",
]