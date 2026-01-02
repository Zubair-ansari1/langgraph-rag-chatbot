import os
import sqlite3
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from tools import tools

load_dotenv()

os.environ["LANGSMITH_PROJECT"] = "chatbot_tools_RAG"

# initialize LLM
llm = ChatGroq(model="openai/gpt-oss-120b")

llm_with_tools = llm.bind_tools(tools)  # LLM with tools


# messages state
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    # add_messages appends new messages into above list


# define graph nodes
def chat_node(state: ChatState):
    """LLM node that may answer or request a tool call."""

    system_message = SystemMessage(
        content=(
            """You are a helpful assistant. For questions regarding stored PDF call the rag_tool,
            You can also use the web search, and calculator tools when needed or query related to it.
            Keep you response concise, accurate, brief and LESS than 100 words."""
        )
    )

    # send system message and state messages
    messages = [system_message, *state["messages"][-10:]]

    response = llm_with_tools.invoke(messages)

    return {"messages": [response]}


tool_node = ToolNode(tools)  # tool nodes

# define checkpointer as sqlite saver for local persistence
conn = sqlite3.connect(database="chatbot.db", check_same_thread=False)
checkpointer = SqliteSaver(conn=conn)

# initialize graph

graph = StateGraph(ChatState)

# add nodes
graph.add_node("chat_node", chat_node)
graph.add_node("tools", tool_node)

# add edges
graph.add_edge(START, "chat_node")
graph.add_conditional_edges("chat_node", tools_condition)
graph.add_edge("tools", "chat_node")

chatbot = graph.compile(checkpointer=checkpointer)


# function to retrieve all unique thread/thread_ids
def get_all_threads():
    threads = set()
    for checkpoint in checkpointer.list(None):
        threads.add(checkpoint.config["configurable"]["thread_id"])
    return list(threads)
