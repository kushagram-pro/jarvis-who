import re
import requests
from pathlib import Path
from typing import Optional

try:
    from duckduckgo_search import DDGS
    DDG_OK = True
except ImportError:
    DDG_OK = False

try:
    from bs4 import BeautifulSoup
    BS4_OK = True
except ImportError:
    BS4_OK = False

try:
    from pypdf import PdfReader
    PYPDF_OK = True
except ImportError:
    PYPDF_OK = False

from agents.base_agent import BaseAgent

class ResearchAgent(BaseAgent):

    @property
    def tools(self) -> list:
        return [
            {
                "name": "web_search",
                "description": "Search the web using DuckDuckGo",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "query":      {"type": "string"},
                        "max_results": {"type": "integer", "default": 5}
                    },
                    "required": ["query"]
                }
            },
            {
                "name": "fetch_url",
                "description": "Fetch and extract text content from a URL",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "url": {"type": "string"}
                    },
                    "required": ["url"]
                }
            },
            {
                "name": "read_pdf",
                "description": "Extract text from a PDF file",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"}
                    },
                    "required": ["path"]
                }
            },
            {
                "name": "summarise",
                "description": "Summarise a block of text using Claude",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "text":   {"type": "string"},
                        "length": {"type": "string",
                                   "enum": ["short", "medium", "detailed"],
                                   "default": "short"}
                    },
                    "required": ["text"]
                }
            },
            {
                "name": "answer_question",
                "description": "Answer a question using web search + Claude reasoning",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "question": {"type": "string"}
                    },
                    "required": ["question"]
                }
            },
        ]
    
    def run(self, task: str, context: dict) -> str:
        self.log(f"Task: {task}")
 
        system = (
            "You are the research agent for JARVIS. "
            "Given a task, call the most appropriate tool. "
            "For general questions, prefer answer_question. "
            "For specific URLs, use fetch_url. "
            "For local files ending in .pdf, use read_pdf."
        )

        response = self.ask_claude_with_tools(task, system=system)
        if isinstance(response, dict) and "error" in response:
            return self.format_result(False, response["error"])
        
        tool_use = None
        for block in response.content:
            if block.type == "tool_use":
                tool_use = block
                break
        
        if not tool_use:
            text_blocks = [b.text for b in response.content if hasattr(b, "text")]
            return " ".join(text_blocks) if text_blocks else "Couldn't determine what to research."
        
        return self._execute_tool(tool_use.name, tool_use.input)
    
    def _execute_tool(self, tool_name: str, inputs: dict) -> str:
        dispatch = {
            "web_search":      self._web_search,
            "fetch_url":       self._fetch_url,
            "read_pdf":        self._read_pdf,
            "summarise":       self._summarise,
            "answer_question": self._answer_question,
        }
        fn = dispatch.get(tool_name)
        if not fn:
            return self.format_result(False, f"Unknown tool: {tool_name}")
        try:
            return fn(**inputs)
        except Exception as e:
            self.log_error(f"{tool_name} error: {e}")
            return self.format_result(False, str(e))
 
    def _web_search(self, query: str, max_results: int = 5) -> str:
        if not DDG_OK:
            return self.format_result(False, "duckduckgo_search not installed.")
        results = []
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=max_results):
                results.append(f"• {r['title']}: {r['body'][:150]}")
        if not results:
            return f"No results found for '{query}'."
        return f"Search results for '{query}':\n" + "\n".join(results)
 
    def _fetch_url(self, url: str) -> str:
        if not BS4_OK:
            return self.format_result(False, "beautifulsoup4 not installed.")
        try:
            resp = requests.get(url, timeout=10,
                                headers={"User-Agent": "Mozilla/5.0"})
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "html.parser")
            # Remove scripts, styles, nav, footer
            for tag in soup(["script", "style", "nav", "footer", "header"]):
                tag.decompose()
            text = soup.get_text(separator="\n", strip=True)
            # Collapse whitespace
            text = re.sub(r"\n{3,}", "\n\n", text)
            return text[:3000]   # cap to avoid huge context
        except Exception as e:
            return self.format_result(False, f"Fetch failed: {e}")
 
    def _read_pdf(self, path: str) -> str:
        if not PYPDF_OK:
            return self.format_result(False, "pypdf not installed.")
        p = Path(path).expanduser()
        if not p.exists():
            return self.format_result(False, f"File not found: {path}")
        reader = PdfReader(str(p))
        text = "\n".join(
            page.extract_text() or "" for page in reader.pages
        )
        return text[:4000] if text.strip() else "No text found in PDF."
 
    def _summarise(self, text: str, length: str = "short") -> str:
        length_map = {
            "short":    "2-3 sentences",
            "medium":   "one paragraph",
            "detailed": "3-4 paragraphs"
        }
        instruction = length_map.get(length, "2-3 sentences")
        prompt = (
            f"Summarise the following text in {instruction}. "
            f"Be direct and factual.\n\n{text[:4000]}"
        )
        return self.ask_claude(prompt, max_tokens=512)
 
    def _answer_question(self, question: str) -> str:
        """
        Search web → pass results to Claude → return grounded answer.
        Two-step: search first, then reason.
        """
        search_results = self._web_search(question, max_results=3)
 
        prompt = (
            f"Answer this question concisely based on the search results below.\n"
            f"Question: {question}\n\n"
            f"Search results:\n{search_results}\n\n"
            f"Give a direct answer in 2-3 sentences. "
            f"If the results don't contain the answer, say so."
        )
        return self.ask_claude(prompt, max_tokens=256)