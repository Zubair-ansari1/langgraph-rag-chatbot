from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_core.tools import tool
from langchain_ollama import OllamaEmbeddings
from langchain_tavily import TavilySearch
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()


persist_dir = "./chroma_db"


# load vectorstore from local path if already saved, if not then load it, generate embeddings then save it on vectorstore with persist directory.
def load_documents():
    embeddings = OllamaEmbeddings(model="nomic-embed-text:v1.5")

    try:
        vectorstore = Chroma(
            persist_directory=persist_dir,
            embedding_function=embeddings,
            collection_name="pdf_docs",
        )

        # check if collection exist or not
        if vectorstore._collection.count() > 0:
            print("Loaded existing vectorstore with documents.")
            return vectorstore.as_retriever(search_kwargs={"k": 3})
        else:
            print("Existing collection is empty. Rebuilding...")

    except Exception as e:
        print("Error", str(e))

    # if local vectorstore doesnt exist load and vectorize the documents
    docs = PyPDFDirectoryLoader("./pdfs").load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=200)

    splits = splitter.split_documents(docs)

    vectorstore = Chroma.from_documents(
        splits,
        embedding=embeddings,
        persist_directory=persist_dir,
        collection_name="pdf_docs",
    )

    return vectorstore.as_retriever(search_kwargs={"k": 3})


retriever = load_documents()


# calculator Tool
@tool
def calculator(expr: str) -> dict:
    """Input is an string expression.
    can take two or more digits for arithmetic operation.
    supports add, mul, sub, div only.
    e.g 2*8, 45+87*9, 36-2+8, etc"""
    try:
        return {"expr": expr, "result": eval(expr)}
    except Exception as e:
        return {"Error": e}


# web search tool
search_tool = TavilySearch(
    max_results=3,
    search_depth="advanced",
    include_answer=True,
)


# RAG Tool
@tool
def rag_tool(query) -> dict:
    """
    Retrieve relevant information from the PDF documents.
    Use this tool when the user asks factual / conceptual questions
    that might be answered from the stored documents.
    available PDF documents are Attention is all you need(transformer),
    Deep residual learning, visualizing and understanding CNN.
    """

    result = retriever.invoke(query)
    context = [doc.page_content for doc in result]

    return {"query": query, "context": context}


tools = [calculator, search_tool, rag_tool]
