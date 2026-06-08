import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.tools import DuckDuckGoSearchResults
from langchain_community.document_loaders import DirectoryLoader, TextLoader, PyPDFLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Load environment variables
load_dotenv()

# Initialize LLM
llm = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite", temperature=0)

# Initialize Embeddings
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-2")

# Initialize Web Search Tool
web_search_tool = DuckDuckGoSearchResults()

# Initialize Vectorstore
persist_directory = "./chroma_db"
collection_name = "adaptive_rag_kb"

def get_retriever():
    """Returns the Chroma retriever, creating it if it doesn't exist."""
    if os.path.exists(persist_directory):
        vectorstore = Chroma(
            collection_name=collection_name, 
            embedding_function=embeddings, 
            persist_directory=persist_directory
        )
    else:
        # Create an empty collection if it doesn't exist
        vectorstore = Chroma(
            collection_name=collection_name, 
            embedding_function=embeddings, 
            persist_directory=persist_directory
        )
    
    return vectorstore.as_retriever()

retriever = get_retriever()

def ingest_documents(directory_path: str):
    """Utility to load documents from a directory and add them to Chroma."""
    print(f"Loading documents from {directory_path}...")
    
    documents = []
    
    # Text
    text_loader = DirectoryLoader(directory_path, glob="**/*.txt", loader_cls=TextLoader)
    documents.extend(text_loader.load())
    
    # PDF
    pdf_loader = DirectoryLoader(directory_path, glob="**/*.pdf", loader_cls=PyPDFLoader)
    documents.extend(pdf_loader.load())
    
    # DOCX
    # (Requires Docx2txtLoader, installed via python-docx or docx2txt)
    # We will just rely on text and pdf for this basic example, or we can use custom loader.
    
    if not documents:
        print("No documents found.")
        return
        
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    docs = text_splitter.split_documents(documents)
    print(f"Split into {len(docs)} total chunks.")
    
    # Filter out empty chunks which break embeddings
    docs = [doc for doc in docs if doc.page_content.strip()]
    
    print(f"Adding {len(docs)} valid chunks to Chroma sequentially...")
    
    # Initialize vectorstore
    vectorstore = Chroma(
        collection_name=collection_name, 
        embedding_function=embeddings, 
        persist_directory=persist_directory
    )
    
    # Add documents one by one to avoid embedding batching bugs
    import time
    for i, doc in enumerate(docs):
        try:
            vectorstore.add_documents([doc])
            # Sleep slightly to avoid free tier rate limits
            time.sleep(0.5)
        except Exception as e:
            print(f"Failed to embed chunk {i}: {e}")
            
    print("Ingestion complete.")
