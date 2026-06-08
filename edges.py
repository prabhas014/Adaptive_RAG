from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from state import GraphState
from utils import llm

# --- Pydantic Models for Structured Output ---

class RouteQuery(BaseModel):
    """Route a user query to the most relevant datasource."""
    datasource: str = Field(
        description="Given a user question choose to route it to web_search or vectorstore.",
    )

class GradeHallucinations(BaseModel):
    """Binary score for hallucination present in generation answer."""
    binary_score: str = Field(description="Answer is grounded in the facts, 'yes' or 'no'")

class GradeAnswer(BaseModel):
    """Binary score to assess answer addresses question."""
    binary_score: str = Field(description="Answer addresses the question, 'yes' or 'no'")

# --- Edges / Routers ---

def route_question(state: GraphState):
    """
    Route question to web search or RAG.

    Args:
        state (dict): The current graph state

    Returns:
        str: Next node to call
    """
    print("---ROUTE QUESTION---")
    question = state["question"]
    
    system = """You are an expert at routing a user question to a vectorstore or web search.
    The vectorstore contains documents related to our local knowledge base.
    Use the vectorstore for questions on these topics. Otherwise, use web-search."""
    route_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system),
            ("human", "{question}"),
        ]
    )
    
    question_router = route_prompt | llm.with_structured_output(RouteQuery)
    source = question_router.invoke({"question": question})
    
    if source.datasource == "web_search":
        print("---ROUTE QUESTION TO WEB SEARCH---")
        return "web_search"
    elif source.datasource == "vectorstore":
        print("---ROUTE QUESTION TO RAG---")
        return "vectorstore"
    else: # Fallback
        return "vectorstore"

def decide_to_generate(state: GraphState):
    """
    Determines whether to generate an answer, or re-generate a question for web search.

    Args:
        state (dict): The current graph state

    Returns:
        str: Binary decision for next node to call
    """
    print("---ASSESS GRADED DOCUMENTS---")
    web_search = state.get("web_search")
    
    if web_search == "Yes":
        print("---DECISION: ALL DOCUMENTS ARE NOT RELEVANT TO QUESTION, INCLUDE WEB SEARCH---")
        return "web_search"
    else:
        print("---DECISION: GENERATE---")
        return "generate"

def grade_generation_v_documents_and_question(state: GraphState):
    """
    Determines whether the generation is grounded in the document and answers question.

    Args:
        state (dict): The current graph state

    Returns:
        str: Decision for next node to call
    """
    print("---CHECK HALLUCINATIONS---")
    question = state["question"]
    documents = state["documents"]
    generation = state["generation"]

    # Prompt for Hallucination Grader
    hallucination_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "You are a grader assessing whether an LLM generation is grounded in / supported by a set of retrieved facts. \n"
             "Give a binary score 'yes' or 'no'. 'Yes' means that the answer is grounded in / supported by the set of facts."),
            ("human", "Set of facts: \n\n {documents} \n\n LLM generation: {generation}"),
        ]
    )
    hallucination_grader = hallucination_prompt | llm.with_structured_output(GradeHallucinations)
    
    docs_text = "\n\n".join(doc.page_content for doc in documents)
    score = hallucination_grader.invoke({"documents": docs_text, "generation": generation})
    grade = score.binary_score

    if grade == "yes":
        print("---DECISION: GENERATION IS GROUNDED IN DOCUMENTS---")
        print("---CHECK ANSWER CONTAINS QUESTION RELVANCE---")
        # Prompt for Answer Grader
        answer_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", "You are a grader assessing whether an answer addresses / resolves a question \n"
                 "Give a binary score 'yes' or 'no'. Yes' means that the answer resolves the question."),
                ("human", "User question: \n\n {question} \n\n LLM generation: {generation}"),
            ]
        )
        answer_grader = answer_prompt | llm.with_structured_output(GradeAnswer)
        score = answer_grader.invoke({"question": question, "generation": generation})
        answer_grade = score.binary_score
        if answer_grade == "yes":
            print("---DECISION: GENERATION ADDRESSES QUESTION---")
            return "useful"
        else:
            print("---DECISION: GENERATION DOES NOT ADDRESS QUESTION---")
            return "not useful"
    else:
        print("---DECISION: GENERATION IS NOT GROUNDED IN DOCUMENTS, RE-TRY---")
        return "not supported"
