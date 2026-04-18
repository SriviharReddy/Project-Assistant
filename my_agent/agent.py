import logging
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from my_agent.utils.state import AgentState
from my_agent.utils.nodes import retrieve_node, generate_node, web_search_node, evaluate_node

logger = logging.getLogger(__name__)

# Define standard conditional router
def route_after_evaluation(state: AgentState):
    """Routes state based on evaluation score and loop count."""
    if state["evaluation_passed"]:
        logger.info("--- DECISION: ANSWER IS GOOD! ENDING WORKFLOW ---")
        return END
    
    if state["loop_count"] >= 3:
        logger.warning("--- DECISION: MAX LOOPS REACHED. ENDING WORKFLOW ---")
        return END
    
    logger.info("--- DECISION: FAILED EVALUATION. LOOPING BACK VIA WEB SEARCH ---")
    return "web_search"

# Initialize StateGraph
workflow = StateGraph(AgentState)

# Add Nodes
workflow.add_node("retrieve", retrieve_node)
workflow.add_node("generate", generate_node)
workflow.add_node("evaluate", evaluate_node)
workflow.add_node("web_search", web_search_node)

# Add Edges
workflow.add_edge(START, "retrieve")
workflow.add_edge("retrieve", "generate")
workflow.add_edge("generate", "evaluate")

# Add Conditional Edges
workflow.add_conditional_edges(
    "evaluate",
    route_after_evaluation,
    {
        "web_search": "web_search",
        END: END
    }
)
workflow.add_edge("web_search", "generate")

# Compile Graph with in-memory checkpointer (Single-Session Memory only)
memory = MemorySaver()
graph = workflow.compile(checkpointer=memory)
