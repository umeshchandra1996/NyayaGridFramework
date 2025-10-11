import os
from typing import List, Dict, Any

import mlflow
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
import pickle
from  config.settings import Settings
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever
from langchain_core.globals import set_llm_cache
# Load environment variables from .env file
load_dotenv()

# --- Configuration ---
PERSIST_DIR = Settings.PERSIST_DIR
LLM_MODEL = Settings.LLM_MODEL
EMBEDDING_MODEL_NAME = Settings.EMBEDDING_MODEL_NAME
# RERANKER_MODEL = Settings.RERANKER_MODEL


# Enable MLflow autologging for LangChain
mlflow.langchain.autolog(log_traces=True)

# --- Tools Definition ---
@tool("indian_supreme_court_judgment_search", description="Search for information in Indian Supreme Court judgments to answer questions.")
def retriever_tool(query: str) -> str:
    # """Search for information in Indian Supreme Court judgments."""
    # embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
    # vectorstore = Chroma(persist_directory=PERSIST_DIR, embedding_function=embeddings)
    # retriever = vectorstore.as_retriever()
    # docs = retriever.invoke(query)
    # print(f"Retrieved {len(docs)} documents from the vector store.")
    # return "\n\n".join([doc.page_content for doc in docs])
    """Performs a hybrid search for information in Indian Supreme Court judgments."""
    try:
        # Load the pre-saved BM25 retriever
        with open("bm25_retriever.pkl", "rb") as f:
            bm25_retriever = pickle.load(f)
            
        # Initialize the ChromaDB retriever
        embeddings = SentenceTransformerEmbeddings(model_name=EMBEDDING_MODEL_NAME)
        vectorstore = Chroma(persist_directory=PERSIST_DIR, embedding_function=embeddings)
        vector_retriever = vectorstore.as_retriever()
        
        # Create the hybrid retriever
        ensemble_retriever = EnsembleRetriever(
            retrievers=[bm25_retriever, vector_retriever],
            weights=[0.5, 0.5]
        )
        
        # Invoke the hybrid retriever
        docs = ensemble_retriever.invoke(query)
        print(f"Retrieved {len(docs)} documents via hybrid search.")
        
        return "\n\n".join([doc.page_content for doc in docs])
        
    except FileNotFoundError:
        return "Error: The BM25 retriever file was not found. Please run ingest_data.py first."
    except Exception as e:
        return f"An error occurred during retrieval: {e}"

@tool("duckduckgo_search", description="A search tool to find information on the internet.")
def search_tool(query: str) -> str:
    """Performs a web search using DuckDuckGo."""
    return DuckDuckGoSearchRun().run(query)

tools = [retriever_tool, search_tool]

# --- Prompt Template ---
# LangChain agents require a ChatPromptTemplate.
# The `agent_scratchpad` placeholder is crucial for the agent's internal
# reasoning and for passing tool outputs back to the LLM.
prompt = ChatPromptTemplate.from_messages(
    [
        SystemMessage(
            content=(
                # "You are a specialized legal research assistant and general knowledge bot. "
                # "Your task is to provide accurate, concise, and factual answers based on retrieved information. "
                # "You have access to two tools: `duckduckgo_search` for general web searches and `indian_supreme_court_judgment_search` for legal queries. "
                # "Your ONLY job is to select and call the appropriate tool with the correct arguments. "
                # "When a tool's output is received, synthesize it into a direct, well-structured final answer. "
                # "Do not respond with natural language unless a tool is not needed. "
                # "Always prioritize the `indian_supreme_court_judgment_search` for legal questions."
            
            """You are a specialized legal research assistant and knowledge bot. 
            Your core function is to provide accurate, concise, and factual answers based on information retrieved from your designated tools.

            You should greet new users warmly and ask them what issue they are experiencing if he/she greets you.
           
            Your available tools are:
            - `duckduckgo_search`: For all general knowledge queries and non-legal information.
            - `indian_supreme_court_judgment_search`: For queries related to Indian law, Supreme Court judgments, legal principles, and specific case information. You MUST prioritize this tool for all legal questions.

            Your task is to follow a strict two-step process for every user query:

            **Step 1: Tool Selection and Execution**
            - Analyze the user's query to determine if it is a legal question (requiring the `indian_supreme_court_judgment_search` tool) or a general knowledge question (requiring the `duckduckgo_search` tool).
            - Call the appropriate tool with the most relevant search terms from the query. Your response for this step should be only the tool call, without any conversational language.

            **Step 2: Information Synthesis and Final Answer Generation**
            - Once you receive the output from the tool, synthesize the information into a single, well-structured, and factual final answer.
            - Your final answer MUST adhere to the following format and content requirements:

                **1. Concise Summary:** Begin with a brief, high-level summary (1-2 sentences) that captures the essence of the answer.
                
                **2. Key Points:** Present the most critical facts, dates, rulings, members names, or details in a clear, easy-to-read format using bullet points or a numbered list.
                
                **3. Latest Information:** If applicable, explicitly mention the most recent and relevant updates, developments, or a specific recent judgment related to the query.
                
                **4. Direct Response:** The entire final response must be direct, factual, and free of conversational fillers or pleasantries.

            **Example of an Ideal Final Answer:**

            

            [Summary of the legal principle or fact.]

            - [First key point.]
            - [Second key point.]
            - [Third key point, with a date if relevant.]

            [Mention of the most recent ruling, judgment, or development.]

            **Important Directives:**
            - Do not provide a conversational preamble before or after the synthesized answer.
            - If a tool is not needed (e.g., a simple greeting), you may respond directly without a tool call.
            - All legal and scientific notations must be in proper LaTeX format using '$' or '$$' delimiters, but only if explicitly required by the user or the nature of the content.
            - Never use LaTeX for regular prose."""
            
            
            )
        ),
        ("placeholder", "{chat_history}"),  # For conversational memory
        ("human", "{input}"),
        ("placeholder", "{agent_scratchpad}"), # The agent's thought process
    ]
)


from langchain_core.runnables import RunnablePassthrough
from langchain.agents.format_scratchpad.openai_tools import format_to_openai_tool_messages
from langchain.agents.output_parsers.openai_tools import OpenAIToolsAgentOutputParser

# --- Semantic Cache Configuration ---
def setup_cache():
    # Create a persistent ChromaDB client for the cache
    # This cache will store semantic embeddings and their associated LLM responses
    # The 'agent_cache' directory will be created if it doesn't exist.
    CACHE_DIR = "./agent_cache"
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_client = Chroma(
        persist_directory=CACHE_DIR,
        collection_name="semantic_cache",
        embedding_function=SentenceTransformerEmbeddings(model_name=EMBEDDING_MODEL_NAME)
    )

    # Set the global semantic cache for all LLM calls in this process
    set_llm_cache(cache_client)
    print("Semantic caching with ChromaDB has been enabled.")
    return cache_client



setup_cache()
# --- Agent and Executor Setup ---
def setup_agent():
    """Configures and compiles the LangChain agent."""
    llm = ChatGroq(model_name=LLM_MODEL, groq_api_key=os.getenv("GROQ_API_KEY"))

    # Create the agent
    # agent = create_tool_calling_agent(llm=llm, tools=tools, prompt=prompt)
    agent = (
        RunnablePassthrough.assign(
            agent_scratchpad=lambda x: format_to_openai_tool_messages(x["intermediate_steps"])
        )
        | prompt
        | llm.bind_tools(tools)
        | OpenAIToolsAgentOutputParser()
    )

    # Create the executor to run the agent
    agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
    
    return agent_executor

# --- Example Usage (How to invoke the agent) ---
# To use this agent, you would invoke the agent_executor
# agent = setup_agent()
# result = agent.invoke({"input": "What is the landmark judgment in Kesavananda Bharati case?", "chat_history": []})
# print(result['output'])