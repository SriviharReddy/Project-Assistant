import logging
from typing import Dict, Any
from pydantic import BaseModel, Field
from dotenv import load_dotenv

# Load environment variables at import time
load_dotenv()

logger = logging.getLogger(__name__)

from langchain_deepseek import ChatDeepSeek  # noqa: E402
from langchain_core.messages import SystemMessage, HumanMessage  # noqa: E402

from my_agent.utils.state import AgentState  # noqa: E402
from my_agent.utils.tools import get_retriever, get_web_search_tool  # noqa: E402

# Setup DeepSeek-V4-Flash LLM with thinking explicitly disabled
model = ChatDeepSeek(
    model="deepseek-v4-flash", 
    temperature=0,
    extra_body={"thinking": {"type": "disabled"}}
)

# Setup tools
retriever = get_retriever()
web_search_tool = get_web_search_tool()

# Define Grader Pydantic Schema for Structured Output
class GradeAnswer(BaseModel):
    """Binary score for hallucination and relevance checks."""
    hallucination_score: str = Field(
        description="Is the answer supported by/grounded in the retrieved documents? 'yes' or 'no'"
    )
    relevance_score: str = Field(
        description="Does the answer directly address the user's query? 'yes' or 'no'"
    )
    feedback: str = Field(
        description="If 'no' to either score, provide explicit feedback on what is incorrect or missing."
    )

grader_llm = model.with_structured_output(GradeAnswer)


def retrieve_node(state: AgentState) -> Dict[str, Any]:
    """Retrieves relevant project documents from the Chroma DB."""
    logger.info("--- RETRIEVING DOCS ---")
    query = state["user_query"]
    docs = retriever.invoke(query)
    
    # Format documents for state serialization
    formatted_docs = [
        {"content": doc.page_content, "metadata": doc.metadata}
        for doc in docs
    ]
    return {"documents": formatted_docs}


def generate_node(state: AgentState) -> Dict[str, Any]:
    """Generates an answer using RAG and any existing loop feedback."""
    logger.info("--- GENERATING ANSWER ---")
    messages = state["messages"]
    docs = state["documents"]
    feedback = state.get("evaluation_feedback", "")
    
    # Format context docs
    context = "\n\n".join([f"Source: {d['metadata'].get('source', 'Unknown')}\nContent: {d['content']}" for d in docs])
    
    system_prompt = f"""You are a helpful Project Assistant. 
Answer the user's query using the retrieved project documentation context below.
If you do not know the answer or the context is insufficient, explain what is missing.

Retrieved Context:
{context}
"""
    
    # If looping and we have grader feedback
    if feedback:
        system_prompt += f"\n\nCRITICAL: Your previous response was evaluated and failed with the following feedback:\n{feedback}\nPlease refine your response to correct these points, using the context or external search results provided in the chat history."

    # Construct chat payload
    chat_messages = [SystemMessage(content=system_prompt)] + messages
    response = model.invoke(chat_messages)
    
    return {
        "messages": [response],
        "loop_count": state.get("loop_count", 0) + 1
    }


def web_search_node(state: AgentState) -> Dict[str, Any]:
    """Fallback node to search the web if retrieved docs are insufficient/graded negatively."""
    logger.info("--- WEB SEARCH FALLBACK ---")
    query = state["user_query"]
    feedback = state.get("evaluation_feedback", "")
    
    # Incorporate the feedback in the search query if helpful
    search_query = f"{query} {feedback}".strip()[:100]
    search_results = web_search_tool.invoke(search_query)
    
    # Format search results as a new document
    results_list = []
    if isinstance(search_results, dict) and "results" in search_results:
        results_list = search_results["results"]
    elif isinstance(search_results, list):
        results_list = search_results

    formatted_docs = state["documents"] + [
        {
            "content": result.get("content", ""),
            "metadata": {"source": result.get("url", ""), "type": "web_search"}
        }
        for result in results_list
    ]
    
    return {"documents": formatted_docs}


def evaluate_node(state: AgentState) -> Dict[str, Any]:
    """Evaluates the generated answer for grounding and query relevance."""
    logger.info("--- EVALUATING ANSWER ---")
    docs = state["documents"]
    latest_message = state["messages"][-1].content
    query = state["user_query"]
    
    # Format docs for grader context
    context = "\n\n".join([d["content"] for d in docs])
    
    grader_prompt = f"""You are an objective auditor. Grade the generated answer against the retrieved context and the user query.
    
User Query: {query}
Retrieved Context: {context}
Generated Answer: {latest_message}
"""
    
    grade = grader_llm.invoke([
        SystemMessage(content="You grade assistant answers. Be strict."),
        HumanMessage(content=grader_prompt)
    ])
    
    passed = (grade.hallucination_score == "yes" and grade.relevance_score == "yes")
    
    return {
        "evaluation_passed": passed,
        "evaluation_feedback": grade.feedback if not passed else ""
    }
