# RAG Project Assistant MVP

A hybrid private-cloud Project Assistant featuring local embedding generation and cloud-based reasoning:
* **Local Embeddings**: Ollama (`qwen3-embedding:0.6b`) + Chroma DB.
* **Reasoning & Grading LLM**: DeepSeek V4 Flash (`deepseek-v4-flash`) with thinking/reasoning explicitly disabled for maximum throughput.
* **Orchestration**: LangGraph 1.0+ featuring a self-correcting Evaluator Loop.
* **Web Search**: Tavily Search.
* **Interface**: Plain, stock Streamlit.

## Setup

1. Pull the local embedding model:
   ```bash
   ollama pull qwen3-embedding:0.6b
   ```

2. Add environment keys to `.env`:
   ```env
   DEEPSEEK_API_KEY=your_key_here
   TAVILY_API_KEY=your_key_here
   ```

3. Install dependencies:
   ```bash
   uv sync
   ```

4. Place your markdown documentation under `./docs/`.

5. Ingest documentation:
   ```bash
   uv run python ingest.py
   ```

6. Launch UI:
   ```bash
   uv run streamlit run app.py
   ```
