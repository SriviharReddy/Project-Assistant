from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_tavily import TavilySearch

def get_embeddings():
    """Returns local Ollama embeddings configuration."""
    return OllamaEmbeddings(model="qwen3-embedding:0.6b")

def get_vectorstore():
    """Initializes and returns the Chroma VectorStore."""
    embeddings = get_embeddings()
    return Chroma(
        persist_directory="./chroma_db",
        embedding_function=embeddings
    )

def get_retriever():
    """Initializes and returns the Chroma retriever object."""
    vectorstore = get_vectorstore()
    return vectorstore.as_retriever(search_kwargs={"k": 4})

def get_web_search_tool():
    """Initializes and returns the Tavily Web Search Tool."""
    return TavilySearch(max_results=3)
