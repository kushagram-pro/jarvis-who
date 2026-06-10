from typing import Optional
from agents.base_agent import BaseAgent


try:
    import chromadb
    from chromadb.utils import embedding_functions
    CHROMA_OK = True
except ImportError:
    CHROMA_OK = False

CHROMA_PATH = "memory/chroma_db"

class MemoryAgent(BaseAgent):

    def __init__(self):
        super().__init__()
        self._collection = None
        if CHROMA_OK:
            try:
                client = chromadb.PersistentClient(path=CHROMA_PATH)
                self._collection = client.get_or_create_collection(
                    name = "jarvis_memory",
                    metadata = {"hnsw:space": "cosine"}
                )
                self.log("ChromaDB initialized successfully.")
            except Exception as e:
                self.log_error(f"ChromaDB init failed: {e}")
    
    @property
    def tools(self) -> list:
        return [
            {
                "name": "store",
                "description": "Store a memory with optional tags",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "content":    {"type": "string"},
                        "tags":       {"type": "array",
                                       "items": {"type": "string"}},
                        "session_id": {"type": "string"}
                    },
                    "required": ["content"]
                }
            },
            {
                "name": "retrieve",
                "description": "Semantically search stored memories",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "query":      {"type": "string"},
                        "n_results":  {"type": "integer", "default": 3}
                    },
                    "required": ["query"]
                }
            },
            {
                "name": "list_recent",
                "description": "List the most recent memories",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "n": {"type": "integer", "default": 5}
                    }
                }
            },
        ]
    
    def run(self, task: str, context: dict) -> str:
        self.log(f"Task: {task}")
        if not CHROMA_OK or not self._collection:
            return self.format_result(False, "ChromaDB not available.")
 
        response = self.ask_claude_with_tools(task)
        if isinstance(response, dict) and "error" in response:
            return self.format_result(False, response["error"])
 
        tool_use = None
        for block in response.content:
            if block.type == "tool_use":
                tool_use = block
                break
 
        if not tool_use:
            return "Couldn't determine memory operation."
 
        return self._execute_tool(tool_use.name, tool_use.input)
 
    def _execute_tool(self, tool_name: str, inputs: dict) -> str:
        dispatch = {
            "store":       self._store,
            "retrieve":    self._retrieve,
            "list_recent": self._list_recent,
        }
        fn = dispatch.get(tool_name)
        if not fn:
            return self.format_result(False, f"Unknown tool: {tool_name}")
        try:
            return fn(**inputs)
        except Exception as e:
            return self.format_result(False, str(e))
 
    def _store(self, content: str,
               tags: Optional[list] = None,
               session_id: Optional[str] = None) -> str:
        import uuid, time
        doc_id = str(uuid.uuid4())
        meta = {
            "timestamp":  str(time.time()),
            "tags":       ",".join(tags or []),
            "session_id": session_id or "default"
        }
        self._collection.add(
            documents=[content],
            metadatas=[meta],
            ids=[doc_id]
        )
        return self.format_result(True, f"Stored memory: {content[:60]}...")
 
    def _retrieve(self, query: str, n_results: int = 3) -> str:
        results = self._collection.query(
            query_texts=[query],
            n_results=min(n_results, self._collection.count() or 1)
        )
        docs = results.get("documents", [[]])[0]
        if not docs:
            return "No relevant memories found."
        return "Relevant memories:\n" + "\n".join(f"• {d}" for d in docs)
 
    def _list_recent(self, n: int = 5) -> str:
        count = self._collection.count()
        if count == 0:
            return "No memories stored yet."
        results = self._collection.get(limit=n)
        docs = results.get("documents", [])
        return "Recent memories:\n" + "\n".join(f"• {d}" for d in docs)