from typing import List, Dict, Any, TypedDict
from langchain_core.messages import BaseMessage

class AgentState(TypedDict):
    """
    Represents the state of our evaluation loop.
    """
    messages: List[BaseMessage]
    documents: List[Dict[str, Any]]
    evaluation_passed: bool
    evaluation_feedback: str
    loop_count: int
    user_query: str
