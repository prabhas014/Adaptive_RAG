from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from state import GraphState
from config import primary_llm, DOMAIN_CONTEXT

def generate_node(state: GraphState):
    """
    Generate answer based on retrieved documents.
    """
    print("---NODE: GENERATE---")
    question = state["question"]
    documents = state["documents"]
    loop_count = state.get("loop_count", 0)
    
    prompt = ChatPromptTemplate.from_template(
        f"You are an expert AI assistant specializing in: {DOMAIN_CONTEXT}. Use the following pieces of retrieved context to answer the question. "
        "If you don't know the answer, just say that you don't know. Keep the answer concise and strictly grounded in the context.\n\n"
        "Question: {question} \n"
        "Context: {context} \n"
        "Answer:"
    )
    
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    rag_chain = prompt | primary_llm | StrOutputParser()
    
    generation = rag_chain.invoke({"context": format_docs(documents), "question": question})
    return {"documents": documents, "question": question, "generation": generation, "loop_count": loop_count}


def direct_llm_node(state: GraphState):
    """
    Generate answer directly from the LLM without retrieval for trivial/conversational queries.
    """
    print("---NODE: DIRECT LLM GENERATION---")
    question = state["question"]
    
    prompt = ChatPromptTemplate.from_template(
        f"You are an intelligent, helpful AI assistant specializing in: {DOMAIN_CONTEXT}. Answer the user's conversational or trivial query directly, but maintain your persona as a domain expert.\n\n"
        "Question: {question}\n"
        "Answer:"
    )
    
    chain = prompt | primary_llm | StrOutputParser()
    generation = chain.invoke({"question": question})
    
    # Return empty documents since it's a direct generation
    return {"documents": [], "question": question, "generation": generation, "loop_count": 0}


def transform_query_node(state: GraphState):
    """
    Transform the query to produce a better question if retrieved documents were irrelevant.
    """
    print("---NODE: TRANSFORM QUERY---")
    question = state["question"]
    documents = state["documents"]
    loop_count = state.get("loop_count", 0)
    
    # Increment loop count to prevent infinite loops
    loop_count += 1
    
    prompt = ChatPromptTemplate.from_template(
        f"You are generating questions that are optimized for retrieval in the domain: {DOMAIN_CONTEXT}. \n"
        "Look at the input and try to reason about the underlying semantic intent / meaning within this domain. \n"
        "Here is the initial question: \n{question} \n"
        "Formulate an improved, more specific question incorporating necessary domain terminology. OUTPUT ONLY THE REWRITTEN QUESTION TEXT AND NOTHING ELSE. DO NOT CHAT."
    )
    
    chain = prompt | primary_llm | StrOutputParser()
    better_question = chain.invoke({"question": question})
    print(f"Original Query: {question}")
    print(f"Rewritten Query: {better_question}")
    
    return {"documents": documents, "question": better_question, "loop_count": loop_count}
