import uuid
import logging
import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage
from dotenv import load_dotenv

# Configure logging at startup
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

# Import our compiled agent graph
from my_agent.agent import graph  # noqa: E402

load_dotenv()

# Streamlit App Configurations
st.set_page_config(page_title="RAG Project Assistant", page_icon="🤖")

st.title("🤖 RAG Project Assistant (DeepSeek V4 Flash & Ollama)")
st.caption("A helpful assistant with automated evaluation and web search fallback.")

# Generate a unique thread ID for this active browser session to isolate the graph checkpointer in memory
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

# Initialize Chat History in Session State
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display Conversational Chat UI
for msg in st.session_state.messages:
    if isinstance(msg, HumanMessage):
        with st.chat_message("user"):
            st.write(msg.content)
    elif isinstance(msg, AIMessage):
        with st.chat_message("assistant"):
            st.write(msg.content)

# Input Box for User Prompt
user_input = st.chat_input("Ask a question about the project documentation...")

if user_input:
    # Append human message to chat
    st.session_state.messages.append(HumanMessage(content=user_input))
    
    # Display in Chat Container
    with st.chat_message("user"):
        st.write(user_input)
        
    # Run the Agent Workflow with a Streamlit Spinner
    with st.chat_message("assistant"):
        with st.spinner("Analyzing project docs & compiling response..."):
            # Configuration containing the thread id for single session in-memory tracking
            config = {"configurable": {"thread_id": st.session_state.thread_id}}
            
            inputs = {
                "messages": [HumanMessage(content=user_input)], # Send the current query
                "user_query": user_input,
                "loop_count": 0,
                "documents": []
            }
            
            # Streaming outputs from nodes to show background agent process
            status_container = st.container()
            
            for output in graph.stream(inputs, config, stream_mode="updates"):
                # Display updates inside a nice stock Streamlit status container
                for node_name, state_update in output.items():
                    with status_container.expander(f"⚙️ Node: {node_name}", expanded=False):
                        if "documents" in state_update:
                            st.subheader("Retrieved Context:")
                            st.json(state_update["documents"])
                        if "evaluation_passed" in state_update:
                            st.metric(
                                label="Evaluation Passed", 
                                value="Yes" if state_update["evaluation_passed"] else "No"
                            )
                            if state_update.get("evaluation_feedback"):
                                st.warning(state_update["evaluation_feedback"])
            
            # Retrieve the latest checkpoint from graph state
            state_info = graph.get_state(config)
            final_response = state_info.values["messages"][-1]
            
            # Render response
            st.write(final_response.content)
            
            # Save assistant response to session state for display rendering
            st.session_state.messages.append(final_response)
