import os

class Settings:
    """
    Centralized configuration for the RAG application.
    """

    # --- Directory Paths ---
    # BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    PWD = os.getcwd()
    BASE_DIR = PWD
    DATA_DIR = os.path.join(BASE_DIR, "data_pdf_files", "supreme_court_judgments", "Test")
    # PDF_DATA_DIR = r"D:\python\GenAI_E2_Capstone_Project\data_pdf_files\supreme_court_judgments\Test"
    PERSIST_DIR = os.path.join(BASE_DIR, "chroma_db")
    BM25_DOCS_PATH = os.path.join(BASE_DIR, "processed_docs.pkl")

    # --- Model Settings ---
    LLM_MODEL = "llama-3.1-8b-instant" 
    # LLM_MODEL = "llama-3.3-70b-versatile"
    EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
    RERANKER_MODEL = "colbert-v2"  # RAGatouille uses ColBERTv2.0
    
    # --- MLflow Tracking ---
    MLFLOW_TRACKING_URI = "http://127.0.0.1:5000/"
    MLFLOW_EXPERIMENT_NAME = "RAG-Agent-Chatbot"
    MLFLOW_EXPERIMENT_NAME_INGEST = "RAG-Agent-Chatbot-VectorDB-Ingest"

    # --- Retrieval Settings ---
    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 200
    HYBRID_SEARCH_WEIGHTS = (0.5, 0.5)  # Weight for BM25 vs. Vector search

    # --- LangGraph Settings ---
    # Define a state for the agent graph
    AGENT_STATE = {
        "input": str,
        "chat_history": list,
        "response": str,
        "tool_outcome": str
    }

    # --- Tools ---
    TOOLS = ["retriever_tool", "search_tool"]
    RETRIEVER_TOOL_NAME = "retriever_tool"
    RETRIEVER_TOOL_DESC = "Search for information about company documents."

    # --- Streamlit UI ---
    STREAMLIT_TITLE = "Advanced RAG Agent Chatbot"
    ASSISTANT_GREETING = "Hello! I am your advanced RAG agent. How can I help you?"


# Export settings for easy import
settings = Settings()
__all__ = ["settings"]