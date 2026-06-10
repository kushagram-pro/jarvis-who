import re
import os
import subprocess
from pathlib import Path
from typing import Optional

from agents.base_agent import BaseAgent

RUN_TIMEOUT_SEC = 30

MAX_READ_SIZE = 10 * 1024 * 1024  

class CodeAgent(BaseAgent):
    @property
    def tools(self) -> list:
        return [
            {
                "name": "read_file",
                "description": "Read and return the contents of a source file",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "path":      {"type": "string"},
                        "max_lines": {"type": "integer",
                                      "description": "Max lines to read (default all)",
                                      "default": 200}
                    },
                    "required": ["path"]
                }
            },
            {
                "name": "write_file",
                "description": "Write or overwrite a file with new content",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "path":    {"type": "string"},
                        "content": {"type": "string"}
                    },
                    "required": ["path", "content"]
                }
            },
            {
                "name": "edit_file",
                "description": "Find and replace text in a file",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "path":        {"type": "string"},
                        "find":        {"type": "string",
                                        "description": "Text to find (exact match)"},
                        "replace_with": {"type": "string",
                                         "description": "Replacement text"}
                    },
                    "required": ["path", "find", "replace_with"]
                }
            },
            {
                "name": "run_python",
                "description": "Run a Python file or snippet",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "path":    {"type": "string",
                                    "description": "Path to .py file (use this OR snippet)"},
                        "snippet": {"type": "string",
                                    "description": "Python code to run directly"}
                    }
                }
            },
            {
                "name": "run_cpp",
                "description": "Compile a C++ file with g++ and run it",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "path":  {"type": "string",
                                  "description": "Path to .cpp file"},
                        "flags": {"type": "string",
                                  "description": "Compiler flags e.g. '-O2 -std=c++17'",
                                  "default": "-std=c++17 -O2"}
                    },
                    "required": ["path"]
                }
            },
            {
                "name": "run_command",
                "description": "Run a safe whitelisted shell command",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "command": {"type": "string"}
                    },
                    "required": ["command"]
                }
            },
            {
                "name": "git_status",
                "description": "Get git status of the current or specified repo",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "repo_path": {"type": "string",
                                      "description": "Path to repo (defaults to cwd)"}
                    }
                }
            },
            {
                "name": "git_commit",
                "description": "Stage all changes and commit with a message",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "message":   {"type": "string"},
                        "repo_path": {"type": "string"}
                    },
                    "required": ["message"]
                }
            },
            {
                "name": "explain_code",
                "description": "Read a file and explain what it does",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "path":   {"type": "string"},
                        "detail": {"type": "string",
                                   "enum": ["brief", "detailed"],
                                   "default": "brief"}
                    },
                    "required": ["path"]
                }
            },
            {
                "name": "fix_error",
                "description": "Given an error message, suggest a fix for the code",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "error":     {"type": "string",
                                      "description": "The error message or traceback"},
                        "file_path": {"type": "string",
                                      "description": "Path to the file that errored (optional)"}
                    },
                    "required": ["error"]
                }
            },
            {
                "name": "search_in_files",
                "description": "Search for a pattern across files in a directory",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "pattern":   {"type": "string",
                                      "description": "Text or regex to search for"},
                        "directory": {"type": "string",
                                      "description": "Directory to search (default cwd)"},
                        "file_glob": {"type": "string",
                                      "description": "File filter e.g. '*.py' (default all)"}
                    },
                    "required": ["pattern"]
                }
            },
        ]
    
    def run(self, task: str, context: dict) -> str:
        self.log(f"Task: {task}")

        mode = context.get("mode", "work")
        system = (
            "You are the code agent for JARVIS. "
            "Given a task, call the most appropriate tool. "
            f"Current mode: {mode}. "
            "For running code, prefer run_python for .py files and run_cpp for .cpp. "
            "For git operations, always confirm the repo path. "
            "Never suggest destructive operations — use edit_file for modifications."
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
            return " ".join(text_blocks) if text_blocks else "Couldn't determine what to do."
        
        return self._execute_tool(tool_use.name, tool_use.input)
    
    def _execute_tool(self, tool_name: str, inputs: dict) -> str:
        dispatch = {
            "read_file":      self._read_file,
            "write_file":     self._write_file,
            "edit_file":      self._edit_file,
            "run_python":     self._run_python,
            "run_cpp":        self._run_cpp,
            "run_command":    self._run_command,
            "git_status":     self._git_status,
            "git_commit":     self._git_commit,
            "explain_code":   self._explain_code,
            "fix_error":      self._fix_error,
            "search_in_files":self._search_in_files,
        }
        fn = dispatch.get(tool_name)
        if not fn:
            return self.format_result(False, f"Unknown tool: {tool_name}")
        try:
            return fn(**inputs)
        except Exception as e:
            self.log_error(f"{tool_name} error: {e}")
            return self.format_result(False, str(e))
        
    def _read_file(self, path: str, max_lines: int = 200) -> str:
        p = Path(path).expanduser()
        if not p.exists():
            return self.format_result(False, f"File not found: {path}")
        if p.stat().st_size > MAX_READ_SIZE:
            return self.format_result(False, f"File too large (>{MAX_READ_SIZE//1000}KB).")
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        truncated = len(lines) > max_lines
        result = "\n".join(lines[:max_lines])
        if truncated:
            result += f"\n... (truncated, {len(lines)} total lines)"
        return result
 
    def _write_file(self, path: str, content: str) -> str:
        p = Path(path).expanduser()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return self.format_result(True, f"Written to {p}.")
 
    def _edit_file(self, path: str, find: str, replace_with: str) -> str:
        p = Path(path).expanduser()
        if not p.exists():
            return self.format_result(False, f"File not found: {path}")
        original = p.read_text(encoding="utf-8")
        if find not in original:
            return self.format_result(False, f"Text not found in {p.name}.")
        updated = original.replace(find, replace_with, 1)
        p.write_text(updated, encoding="utf-8")
        return self.format_result(True, f"Edited {p.name}.")
    
    def _run_python(self, path: Optional[str] = None,
                    snippet: Optional[str] = None) -> str:
        if snippet:
            # Write to temp file and run
            import tempfile
            with tempfile.NamedTemporaryFile(
                    suffix=".py", delete=False, mode="w") as f:
                f.write(snippet)
                tmp = f.name
            result = self._run_subprocess(["python", tmp])
            os.unlink(tmp)
            return result
 
        if path:
            p = Path(path).expanduser()
            if not p.exists():
                return self.format_result(False, f"File not found: {path}")
            return self._run_subprocess(["python", str(p)],
                                        cwd=str(p.parent))
        return self.format_result(False, "Provide path or snippet.")
 
    def _run_cpp(self, path: str, flags: str = "-std=c++17 -O2") -> str:
        p = Path(path).expanduser()
        if not p.exists():
            return self.format_result(False, f"File not found: {path}")
        binary = p.with_suffix("")
        # Compile
        compile_result = self._run_subprocess(
            f"g++ {flags} {p} -o {binary}",
            shell=True, cwd=str(p.parent)
        )
        if "error" in compile_result.lower() or "failed" in compile_result.lower():
            return f"Compile error:\n{compile_result}"
        # Run
        run_result = self._run_subprocess(str(binary), cwd=str(p.parent))
        return f"Output:\n{run_result}"
 
    def _run_command(self, command: str) -> str:
        """
        Option C safety: whitelist check first, block dangerous commands.
        """
        if not self.is_safe_command(command):
            return self.format_result(
                False,
                f"Command '{command}' is not on the safe whitelist. "
                f"Use the orchestrator approval flow for this."
            )
        return self._run_subprocess(command, shell=True)
 
    def _run_subprocess(self, cmd, shell: bool = False,
                         cwd: Optional[str] = None) -> str:
        try:
            result = subprocess.run(
                cmd,
                shell=shell,
                capture_output=True,
                text=True,
                timeout=RUN_TIMEOUT_SEC,
                cwd=cwd
            )
            output = result.stdout + result.stderr
            return output.strip() if output.strip() else "(no output)"
        except subprocess.TimeoutExpired:
            return self.format_result(False, f"Command timed out after {RUN_TIMEOUT_SEC}s.")
        except Exception as e:
            return self.format_result(False, str(e))
        
    def _git_status(self, repo_path: Optional[str] = None) -> str:
        cwd = str(Path(repo_path).expanduser()) if repo_path else None
        return self._run_subprocess("git status --short", shell=True, cwd=cwd)
 
    def _git_commit(self, message: str,
                     repo_path: Optional[str] = None) -> str:
        cwd = str(Path(repo_path).expanduser()) if repo_path else None
        add  = self._run_subprocess("git add -A", shell=True, cwd=cwd)
        commit = self._run_subprocess(
            f'git commit -m "{message}"', shell=True, cwd=cwd)
        return f"{add}\n{commit}".strip()
    
    def _explain_code(self, path: str, detail: str = "brief") -> str:
        content = self._read_file(path)
        if content.startswith("Failed"):
            return content
        length = "2-3 sentences" if detail == "brief" else "detailed explanation"
        prompt = (
            f"Explain this code in {length}. "
            f"Focus on what it does, not implementation details.\n\n"
            f"File: {Path(path).name}\n\n{content}"
        )
        return self.ask_claude(prompt, max_tokens=512)
 
    def _fix_error(self, error: str,
                    file_path: Optional[str] = None) -> str:
        file_context = ""
        if file_path:
            content = self._read_file(file_path, max_lines=100)
            if not content.startswith("Failed"):
                file_context = f"\n\nFile content:\n{content}"
 
        prompt = (
            f"Fix this error. Be concise — give the fix and one sentence explanation.\n\n"
            f"Error:\n{error}{file_context}"
        )
        return self.ask_claude(prompt, max_tokens=512)
    
    def _search_in_files(self, pattern: str,
                          directory: Optional[str] = None,
                          file_glob: Optional[str] = None) -> str:
        base = Path(directory).expanduser() if directory else Path.cwd()
        glob = file_glob or "*"
        matches = []
        for f in base.rglob(glob):
            if not f.is_file():
                continue
            try:
                text = f.read_text(encoding="utf-8", errors="replace")
                for i, line in enumerate(text.splitlines(), 1):
                    if re.search(pattern, line, re.IGNORECASE):
                        matches.append(f"{f.relative_to(base)}:{i}: {line.strip()}")
                        if len(matches) >= 20:  # cap results
                            break
            except Exception:
                continue
        if not matches:
            return f"No matches for '{pattern}' in {base}."
        return "\n".join(matches)