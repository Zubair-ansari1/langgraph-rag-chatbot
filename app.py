import time
import uuid  # for session/thread ids

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

from chatbot import chatbot, checkpointer, conn, get_all_threads


# function to create new session/thread ids
def new_session():
    thread_id = uuid.uuid4()

    return thread_id


def add_thread_id(thread_id):
    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)


def reset_chat():
    thread_id = new_session()
    st.session_state["thread_id"] = thread_id
    add_thread_id(st.session_state["thread_id"])
    st.session_state["messages"] = []
    st.rerun()


# function to load all saved conversation from local SQlite DB
# langgraph saves message history as states, with inbuilt function function get_state() we can get chat_history of any thread id easily
def load_conversation(thread_id):
    state = chatbot.get_state(config={"configurable": {"thread_id": thread_id}})

    return state.values.get("messages", [])


if "messages" not in st.session_state:
    st.session_state.messages = []

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = new_session()

if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = get_all_threads()

add_thread_id(st.session_state["thread_id"])

for msg in st.session_state.messages:
    if msg["role"] == "user" or msg["role"] == "ai":
        st.chat_message(msg["role"]).markdown(msg["content"])

st.sidebar.title("chatbot using langgraph")

# new chat button for new thread/session
if st.sidebar.button("New chat"):
    reset_chat()

st.sidebar.header("My conversations")

# load all threads in conversation history

for thread_id in reversed(st.session_state["chat_threads"]):
    conv_btn_name = load_conversation(thread_id)
    btn_name = conv_btn_name[0].content if len(conv_btn_name) > 0 else thread_id
    del conv_btn_name
    # st.write(btn_name.content if btn_name.content else thread_id)
    col1, col2 = st.sidebar.columns([4, 1])
    with col1:
        # thread conversation button to change between threads
        if st.sidebar.button(
            f"{str(btn_name)[:30]}" + "...",
            key=f"load_{thread_id}",
            use_container_width=False,
        ):
            st.session_state["thread_id"] = thread_id
            messages = load_conversation(thread_id)

            # load the UI with the saved conversation of current thread_id
            temp_messages = []
            for msg in messages:
                if isinstance(msg, HumanMessage):
                    role = "user"
                elif isinstance(msg, AIMessage):
                    role = "ai"
                else:
                    role = "tool"
                temp_messages.append({"role": role, "content": msg.content})

            st.session_state["messages"] = temp_messages
            st.rerun()

    with col2:
        # delete button to delete a thread and its all messages
        if st.sidebar.button(
            "",
            key=f"confirm_del_{thread_id}",
            help="delete this Thread",
            icon=":material/delete:",
            use_container_width=False,
        ):
            # checkpointer object with builtin delete thread function
            checkpointer.delete_thread(thread_id)
            conn.commit()
            # remove the deleted thread from threads list
            st.session_state["chat_threads"].remove(thread_id)
            if st.session_state.get("thread_id") == thread_id:
                del st.session_state["thread_id"]
                st.session_state["messages"] = []
            st.toast(f"Deleted {thread_id}", icon=":material/delete:")
            time.sleep(0.1)
            st.rerun()
    st.sidebar.markdown("---------")


if user_input := st.chat_input("Enter your query here...", max_chars=120):
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    CONFIG = {
        "configurable": {"thread_id": st.session_state["thread_id"]},
        "metadata": {"thread_id": st.session_state["thread_id"]},
        "run_name": "chat",
    }

    with st.chat_message("ai"):

        def ai_stream():
            for message_chunk, metadata in chatbot.stream(
                {"messages": [HumanMessage(content=user_input)]},
                config=CONFIG,
                stream_mode="messages",
            ):
                if isinstance(message_chunk, AIMessage):
                    yield message_chunk.content
                    time.sleep(0.01)

        try:
            ai_message = st.write_stream(ai_stream())
            st.session_state.messages.append({"role": "ai", "content": ai_message})
            st.rerun()
        except Exception as e:
            st.info(f"Error: {str(e)}")
