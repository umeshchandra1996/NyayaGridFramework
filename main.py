import streamlit as st
import os
import uuid
import mlflow
from langchain_core.messages import AIMessage, HumanMessage
from services import langchain_agent_setup, langgraph_agents_setup
from dotenv import load_dotenv
from config.settings import Settings
from pipelines import data_ingestion
load_dotenv()

mlflow.set_tracking_uri(Settings.MLFLOW_TRACKING_URI)
mlflow.set_experiment(Settings.MLFLOW_EXPERIMENT_NAME)

st.title("Advanced RAG Agent Chatbot")

if st.sidebar.button("Run Data Ingestion"):
 with st.spinner("Ingesting data... This may take a while."):
    data_ingestion.ingest_data()


# agent = setup_agent()
# result = agent.invoke({"input": "What is the landmark judgment in Kesavananda Bharati case?", "chat_history": []})
# print(result['output'])
agent_executor = langchain_agent_setup.setup_agent()

# agent_executor = agent_setup.setup_agent()
agent_executor.verbose = True  # Enable verbose mode for detailed logs
# agent_executor.get_graph().draw_mermaid_png(max_retries=5, draw_method=MermaidDrawMethod.PYPPETEER)
mermaid_code = agent_executor.get_graph().draw_mermaid()

# Print or save the code to a file
# print(mermaid_code)
# or
with open("graph.md", "w") as f:
    f.write("```mermaid\n")
    f.write(mermaid_code)
    f.write("\n```")

if "messages" not in st.session_state:
    st.session_state.messages = [AIMessage(content="Hello! I am your RAG agent. How can I help you?")]
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

for msg in st.session_state.messages:
    st.chat_message(msg.type).write(msg.content)

if prompt := st.chat_input("Enter your query"):
    st.session_state.messages.append(HumanMessage(content=prompt))
    st.chat_message("user").write(prompt)
    human_message = ("human", prompt) 

    # Combine the new human message with the existing chat history
    # Note: st.session_state.messages should already be a list of BaseMessage objects or tuples
    # If st.session_state.messages is a list of tuples, this line is sufficient.
    input_messages = st.session_state.messages + [human_message]
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            with mlflow.start_run(run_name="chatbot_session") as run:
                mlflow.log_param("session_id", st.session_state.session_id)
                
                full_response = agent_executor.invoke({
                    "input": input_messages,
                    "messages": input_messages,
                    "chat_history": st.session_state.messages
                })
                
                # response_text = full_response["messages"][-1].content
                response_text = full_response['output']
                st.write(response_text)
                st.session_state.messages.append(AIMessage(content=response_text))
                
                mlflow.log_param("user_query", prompt)
                mlflow.log_param("agent_response", response_text)
