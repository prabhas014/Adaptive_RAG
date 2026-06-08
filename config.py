import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_cohere import CohereRerank

# Load environment variables
load_dotenv(override=True)

# =====================================================================
# DOMAIN CONTEXT
# =====================================================================
# Define the specific domain for the AI (e.g., Legal, Medical)
DOMAIN_CONTEXT = os.getenv("RAG_DOMAIN", "General Knowledge")

# =====================================================================
# LLM CONFIGURATION
# =====================================================================
# We use Gemini 3.1 Flash Lite for high-quality generation, routing, and grading.
# Temperature is 0 for deterministic grading/routing.
primary_llm = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite", temperature=0)

# =====================================================================
# EMBEDDINGS & RERANKER
# =====================================================================
# State of the art Gemini embeddings
embeddings_model = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-2")

# Cohere cross-encoder for dynamic reranking
# Ensure COHERE_API_KEY is set in your .env
try:
    reranker = CohereRerank(model="rerank-english-v3.0", top_n=3)
except Exception as e:
    print(f"Warning: Cohere Reranker initialization failed. Ensure COHERE_API_KEY is set. Error: {e}")
    reranker = None
