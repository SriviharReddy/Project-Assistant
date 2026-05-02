import os
import argparse
import logging
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from my_agent.utils.tools import get_vectorstore
from dotenv import load_dotenv

# Setup basic logging configuration for CLI execution
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

load_dotenv()

def main():
    parser = argparse.ArgumentParser(description="Ingest project documents to Chroma DB using local Ollama")
    parser.add_argument("--docs-dir", default="./docs", help="Directory containing documents to index")
    args = parser.parse_args()
    
    if not os.path.exists(args.docs_dir):
        os.makedirs(args.docs_dir)
        logger.warning(f"Created '{args.docs_dir}' directory. Please drop your project files (.md, .pdf, etc.) there and run ingest again.")
        return
        
    logger.info(f"Loading documents from {args.docs_dir}...")
    # Load all markdown files
    md_loader = DirectoryLoader(
        args.docs_dir, 
        glob="**/*.md", 
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"}
    )
    raw_md_docs = md_loader.load()
    
    # Load all PDF files using PyMuPDFLoader
    from langchain_community.document_loaders import PyMuPDFLoader
    pdf_loader = DirectoryLoader(
        args.docs_dir, 
        glob="**/*.pdf", 
        loader_cls=PyMuPDFLoader
    )
    raw_pdf_docs = pdf_loader.load()
    
    raw_docs = raw_md_docs + raw_pdf_docs
    
    if not raw_docs:
        logger.warning("No documents found to ingest! Put some markdown (.md) or PDF (.pdf) documents in the 'docs' directory and run this script again.")
        return
        
    logger.info(f"Splitting {len(raw_docs)} documents...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    docs = text_splitter.split_documents(raw_docs)
    
    logger.info("Generating embeddings via local Ollama and writing to Chroma...")
    vectorstore = get_vectorstore()
    vectorstore.add_documents(docs)
    
    logger.info("Ingestion complete! Database stored in ./chroma_db")

if __name__ == "__main__":
    main()
