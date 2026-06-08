from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from state import GraphState
from config import primary_llm, DOMAIN_CONTEXT

# =====================================================================
# PYDANTIC STRUCTURES FOR GRADING
# =====================================================================

class GradeDocuments(BaseModel):
    """Binary score for relevance check on retrieved documents."""
    binary_score: str = Field(description="Documents are relevant to the question, 'yes' or 'no'")

class GradeHallucinations(BaseModel):
    """Binary score for hallucination present in generation answer."""
    binary_score: str = Field(description="Answer is grounded in the facts, 'yes' or 'no'")

class GradeAnswer(BaseModel):
    """Binary score to assess answer addresses question."""
    binary_score: str = Field(description="Answer addresses the question, 'yes' or 'no'")

# =====================================================================
# GRADER NODES & LOGIC
# =====================================================================

def grade_documents_node(state: GraphState):
    """
    Determines whether the retrieved documents are relevant to the question.
    If any document is relevant, we will route to generation. If none are, we route to query rewrite/web search.
    """
    print("---NODE: GRADE DOCUMENTS---")
    question = state["question"]
    documents = state["documents"]
    loop_count = state.get("loop_count", 0)
    
    # Prompt
    prompt = ChatPromptTemplate.from_template(
        f"You are a grader assessing relevance of retrieved documents to a user question within the domain of: {DOMAIN_CONTEXT}. \n"
        "Here are the retrieved documents: \n\n {documents_content} \n\n"
        "Here is the user question: {question} \n"
        "If ANY of the documents contain keyword(s) or semantic meaning related to the user question and the domain, grade it as relevant. \n"
        "Give a binary score 'yes' or 'no' score to indicate whether the documents are relevant to the question."
    )
    
    structured_llm_grader = primary_llm.with_structured_output(GradeDocuments)
    retrieval_grader = prompt | structured_llm_grader

    filtered_docs = []
    web_search = "no"
    
    # Combine docs for batch grading
    docs_content = "\n\n---\n\n".join([d.page_content for d in documents])
    
    if len(documents) > 0:
        score = retrieval_grader.invoke({"question": question, "documents_content": docs_content})
        grade = score.binary_score
        
        if grade.lower() == "yes":
            print("---GRADE: AT LEAST ONE DOCUMENT RELEVANT---")
            filtered_docs = documents
        else:
            print("---GRADE: NO RELEVANT DOCUMENTS FOUND---")
            web_search = "yes"
    else:
        print("---DECISION: NO DOCUMENTS RETRIEVED---")
        web_search = "yes"
        
    return {"documents": filtered_docs, "question": question, "web_search": web_search, "loop_count": loop_count}
