import os
from operator import add
from typing import TypedDict, Annotated, List

import mlflow
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.messages import BaseMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode

# Load environment variables from .env file
load_dotenv()

# --- Configuration ---
PERSIST_DIR = r"D:\python\GenAI_E2_Capstone_Project\pipelines\chroma_db"
# LLM_MODEL = "llama-3.1-8b-instant"  # Groq's LLM
LLM_MODEL="llama-3.3-70b-versatile"


# Enable MLflow autologging for LangChain
mlflow.langchain.autolog(log_traces=True)


# --- System Prompt ---
from langchain_core.messages import SystemMessage

system_prompt = SystemMessage(
    content=(
        "You are a specialized legal research assistant and general knowledge bot. "
        "Your task is to provide accurate, concise, and factual answers. "
        
        "You have access to two tools to help you: "
        "1. **Tool Name: `duckduckgo_search`**\n"
        "   - **Purpose:** For general internet searches, news, or any information not found in legal documents.\n"
        "2. **Tool Name: `indian_supreme_court_judgment_search`**\n"
        "   - **Purpose:** This is your primary tool for all queries related to Indian Supreme Court cases, judgments, and legal precedents. **Always prioritize this tool for legal questions.**\n\n"
        "**Your Operating Instructions:**\n"
        "- **Initial Action:** Analyze the user's query to determine if it's a legal question or a general one.\n"
        "- **Tool Use:** Call the appropriate tool and retrieve the necessary information.\n"
        "- **Response:** Synthesize the information from the tool's output into a direct, well-structured answer. Do not include your internal thoughts or tool calls in the final response. State the final answer clearly."
        "- **Accuracy:** Ensure all answers are factual and based on the retrieved information. If unsure, state that you do not know rather than guessing."
        "Your Operating Instructions:\n"
        "- **If a tool is needed, your response must be a tool call, not a natural language answer.**"
        "- **Always prioritize the `indian_supreme_court_judgment_search` tool for legal questions.**\n"
        "- **Use `duckduckgo_search` for general knowledge or when legal documents do not provide an answer.**\n"
        "- **Provide clear, concise, and accurate answers based on the information retrieved.**\n"
        "- **If the information is not found, honestly state that you do not know.**"
        "- **If a tool's output provides a final answer, synthesize it directly and end the conversation.**\n"
        "- **If a tool returns 'No results found,' try using the other tool if appropriate.**\n"
        "- **If both tools fail to provide an answer, state that you cannot find the information and do not continue searching.**"

    )
)


# --- LangGraph State Definition ---
# The state is a list of messages, annotated to add new messages
class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add]

# --- Helper Functions ---
def get_llm():
    """Returns an instance of the ChatGroq model."""
    return ChatGroq(model_name=LLM_MODEL, groq_api_key=os.getenv("GROQ_API_KEY"))

def get_retriever():
    """Returns a Chroma-based vectorstore retriever."""
    embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = Chroma(persist_directory=PERSIST_DIR, embedding_function=embeddings)
    return vectorstore.as_retriever()

# --- Tools Definition ---
# Use the @tool decorator to create tools from functions
@tool("indian_supreme_court_judgment_search", description="Search for information in Indian Supreme Court judgments to answer questions.")
def retriever_tool(query: str) -> str:
    """Search for information in Indian Supreme Court judgments."""
    retriever = get_retriever()
    docs = retriever.invoke(query)
    print(f"Retrieved {len(docs)} documents from the vector store.")
    return "\n\n".join([doc.page_content for doc in docs])

@tool("duckduckgo_search", description="A search tool to find information on the internet.")
def search_tool(query: str) -> str:
    """Performs a web search using DuckDuckGo."""
    return DuckDuckGoSearchRun().run(query)

def create_tools():
    """Returns a list of defined tools."""
    return [retriever_tool, search_tool]

# --- LangGraph Nodes ---
def call_model(state):
    """Invokes the LLM with the current message history."""
    llm = get_llm()
    tools = create_tools()
    llm_with_tools = llm.bind_tools(tools, tool_choice='auto')
    response = llm_with_tools.invoke([system_prompt] + state["messages"])
    print("Tool Calls:", getattr(response, "tool_calls", None))
    return {"messages": [response]}

# Define the node for executing tools
tool_node = ToolNode(create_tools())

# --- LangGraph Conditional Edge Logic ---
def should_continue(state):
    """Determines whether to call a tool or end the conversation."""
    messages = state["messages"]
    last_message = messages[-1]
    # Check if the last message is an AIMessage with tool calls
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "call_tool"
    # Otherwise, it's a regular chat response, so we end
    return "end"

# --- Main Setup Function ---
def setup_agent():
    """Configures and compiles the LangGraph agent."""
    graph_builder = StateGraph(AgentState)

    # Add nodes to the graph
    graph_builder.add_node("call_model", call_model)
    graph_builder.add_node("call_tool", tool_node)

    # Set the starting point
    graph_builder.set_entry_point("call_model")

    # Add the conditional edge
    graph_builder.add_conditional_edges(
        "call_model", # From the 'call_model' node
        should_continue,
        {
            "call_tool": "call_tool", # Route to 'call_tool' if should_continue returns "call_tool"
            "end": END,              # Otherwise, end the graph
        }
    )

    # After a tool is used, loop back to the 'call_model' node to process the tool's output
    graph_builder.add_edge("call_tool", "call_model")
    # graph_builder.get_graph().draw_mermaid_png()
    return graph_builder.compile()


