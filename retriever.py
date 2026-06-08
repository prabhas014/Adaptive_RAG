import os
from langchain_community.vectorstores import Chroma
from langchain_community.tools import DuckDuckGoSearchResults
from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_core.documents import Document
from config import embeddings_model, reranker
from state import GraphState

# Initialize Chroma Vector DB
persist_directory = "./chroma_db"
collection_name = "adaptive_rag_kb"

def get_retriever():
    """Returns the Chroma retriever."""
    if os.path.exists(persist_directory):
        vectorstore = Chroma(
            collection_name=collection_name, 
            embedding_function=embeddings_model, 
            persist_directory=persist_directory
        )
    else:
        # Create an empty collection if it doesn't exist
        vectorstore = Chroma(
            collection_name=collection_name, 
            embedding_function=embeddings_model, 
            persist_directory=persist_directory
        )
    
    base_retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    
    # If Cohere reranker is available, wrap the base retriever with it
    if reranker:
        compression_retriever = ContextualCompressionRetriever(
            base_compressor=reranker, base_retriever=base_retriever
        )
        return compression_retriever
    return base_retriever

retriever = get_retriever()
web_search_tool = DuckDuckGoSearchResults()

# --- Nodes ---

def retrieve_node(state: GraphState):
    """
    Retrieve documents from Vector DB and apply reranking.

    Args:
        state (dict): The current graph state

    Returns:
        state (dict): New key added to state, documents, that contains retrieved documents
    """
    print("---NODE: RETRIEVE FROM VECTOR DB---")
    question = state["question"]
    loop_count = state.get("loop_count", 0)

    # Retrieval and Reranking
    documents = retriever.invoke(question)
    print(f"Retrieved {len(documents)} documents after reranking.")
    
    return {"documents": documents, "question": question, "loop_count": loop_count}

def web_search_node(state: GraphState):
    """
    Web search based on the question.

    Args:
        state (dict): The current graph state

    Returns:
        state (dict): Updates documents key with appended web results
    """
    print("---NODE: WEB SEARCH---")
    question = state["question"]
    documents = state.get("documents", [])
    loop_count = state.get("loop_count", 0)

    # Web search
    docs = web_search_tool.invoke({"query": question})
    
    # DuckDuckGoSearchResults returns a string, we wrap it in a Document
    web_results = Document(page_content=str(docs), metadata={"source": "web_search"})
    
    documents.append(web_results)
    print(f"Appended Web Search results.")

    return {"documents": documents, "question": question, "loop_count": loop_count}
