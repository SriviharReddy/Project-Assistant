# Project Assistant Documentation

Welcome to the Project Assistant system documentation.

## Architecture

This project is built using:
1. **Orchestrator**: LangGraph 1.0+ providing an Evaluator-Optimizer loop.
2. **LLM**: DeepSeek V4 Flash with thinking/reasoning disabled via the `thinking` parameters (`disabled`).
3. **Embeddings**: Local Ollama instance serving the `qwen3-embedding:0.6b` model.
4. **Vector Store**: Chroma DB persisted in `./chroma_db/`.
5. **Web Search**: Tavily Search integration for fallback details.

## Working Mechanics

* When the user asks a question, the assistant first fetches relevant content from the local Chroma database.
* The assistant synthesizes a draft answer using DeepSeek V4 Flash.
* The grader node reviews the generated answer.
* If the grader passes, the answer is shown. If it fails, the system executes a Tavily Search to gather more details and tries to regenerate the response (up to 3 times).
