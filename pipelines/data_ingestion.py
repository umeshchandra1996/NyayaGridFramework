import os
import mlflow
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from dotenv import load_dotenv
import pickle
from langchain_community.retrievers import BM25Retriever

from config.settings import Settings
load_dotenv()

DATA_DIR = Settings.DATA_DIR
PERSIST_DIR = Settings.PERSIST_DIR
EMBEDDING_MODEL_NAME = Settings.EMBEDDING_MODEL_NAME
CHUNK_SIZE = Settings.CHUNK_SIZE
CHUNK_OVERLAP = Settings.CHUNK_OVERLAP



def ingest_data():
    """Ingests data from multiple file types, creates embeddings, and stores them in ChromaDB."""
    print(f"Starting data ingestion from directory: {DATA_DIR}")
    print(f"Persisting embeddings to directory: {PERSIST_DIR}")
    # mlflow.set_tracking_uri(r"D:\python\GenAI_E2_Capstone_Project\mlruns")
    mlflow.set_tracking_uri(Settings.MLFLOW_TRACKING_URI) 
    mlflow.set_experiment(Settings.MLFLOW_EXPERIMENT_NAME_INGEST)
    mlflow.langchain.autolog()
    if not any(os.listdir(DATA_DIR)):
        print(f"No documents found in {DATA_DIR}. Please add some text or PDF files.")
        return

    raw_documents = []
    for filename in os.listdir(DATA_DIR):
        file_path = os.path.join(DATA_DIR, filename)
        print(f"Loading document: {filename}, path: {file_path}")
        # Use appropriate loader based on file extension
        if filename.endswith(".txt"):
            loader = TextLoader(file_path)
        elif filename.endswith(".pdf") or filename.endswith(".PDF"):
            loader = PyPDFLoader(file_path)
        else:
            print(f"Skipping unsupported file type: {filename}")
            continue
            
        raw_documents.extend(loader.load())
    
    if not raw_documents:
        print("No documents loaded. Please check your data directory.")
        return

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    docs = text_splitter.split_documents(raw_documents)
    
    # Save processed documents to disk for BM25 retrieval
    with open("processed_docs.pkl", "wb") as f:
        pickle.dump(docs, f)

    with mlflow.start_run(run_name="ingest_embeddings"):
        embeddings = SentenceTransformerEmbeddings(model_name=EMBEDDING_MODEL_NAME)
        mlflow.sentence_transformers.log_model(
            model=embeddings.client, 
            name="sentence_transformer_model",
            task="llm/v1/embeddings"
        )
    

        vectorstore = Chroma.from_documents(
            documents=docs, 
            embedding=embeddings, 
            persist_directory=PERSIST_DIR
        )
        # vectorstore.persist()

        mlflow.log_param("data_directory", DATA_DIR)
        mlflow.log_param("persist_directory", PERSIST_DIR)
        mlflow.log_param("embedding_model_name", EMBEDDING_MODEL_NAME)
        mlflow.log_param("chunk_size", CHUNK_SIZE)
        mlflow.log_param("chunk_overlap", CHUNK_OVERLAP)
        print("Data ingestion complete. ChromaDB created.")
        
        # --- Create BM25 Retriever ---
        bm25_retriever = BM25Retriever.from_documents(docs)
        print("BM25 retriever created.")
    
        with open("bm25_retriever.pkl", "wb") as f:
            pickle.dump(bm25_retriever, f)
        mlflow.log_artifact("bm25_retriever.pkl")
        print("BM25 retriever saved as 'bm25_retriever.pkl'")


if __name__ == "__main__":
    ingest_data()
