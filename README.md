# LangGraph Stateful Chatbot Agent


A stateful chatbot Agent built using Langgraph featuring SQLite local persistence, multi-thread conversations, It is also integrated with custom tools such as web search and calculator. More tools can be added easily.

- tools.py - All custom tools are present here.
- chatbot.py - chatbot Stategraph using langgraph is present here.
- app.py - streamlit frontend logic

Features
------

| Feature | Description |
|---------|-------------|
|**Chat persistence** | SQLite checkpointer stores full conversation state per thread |
| **Multi thread UI** | create, switch, delete sessions in sidebar |
| **RAG pipeline** | PDF docs are loaded once, embeddings generation, and stored with local persistence |
| **Tools Integration** | Customs tools(calculator, Tavily search) are integrated for LLM tool calls |
| **Observability** | Langsmith observability integration,  It enables tracing of entire application pipelines, from the initial user input to the final generated output |


Screenshot
--
![screenshot](img1.png)


Tech stack
------
- Python
- Langchain
- Langgraph
- streamlit

Quickstart
------

- Installing dependencies
  ```bash
  pip install -r requirements.txt
- edit your environment variables in `.env` file
- make two directories:
    ```bash
    mkdir chroma_db # for local vectorstore.
    mkdir pdfs # keep PDF docs here for ingestion and loading it into vectorstore.
- run the app
  ```bash
  streamlit run app.py