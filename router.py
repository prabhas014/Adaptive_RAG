from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from state import GraphState
from config import primary_llm, DOMAIN_CONTEXT
from grader import GradeHallucinations, GradeAnswer

# =====================================================================
# PYDANTIC ROUTER MODEL
# =====================================================================

class RouteQuery(BaseModel):
    """Route a user query to the most relevant datasource."""
    datasource: str = Field(
        description="Route the user query to 'web_search', 'vectorstore', or 'direct_llm'. "
                    "'direct_llm' is for trivial/conversational greetings or questions. "
                    "'vectorstore' is for standard factual queries. "
                    "'web_search' is for highly complex, recent, or out-of-domain queries.",
    )

# =====================================================================
# CONDITIONAL EDGES
# =====================================================================

def route_question(state: GraphState):
    """
    Route question to web search, RAG, or direct LLM.
    """
    print("---EDGE: ROUTE QUESTION---")
    question = state["question"]
    
    system = f"""You are an elite intent router for the Anti-Gravity RAG system, specialized in the domain: {DOMAIN_CONTEXT}.
    Evaluate the user's query and route it to the correct subsystem:
    1. 'direct_llm': For greetings (e.g. "hi", "how are you"), trivial chit-chat, or basic arithmetic that doesn't require knowledge retrieval.
    2. 'vectorstore': For questions regarding specific facts, domain knowledge ({DOMAIN_CONTEXT}), or document retrieval.
    3. 'web_search': For questions about recent events, complex multi-hop reasoning not likely in local docs, or if explicitly asked to search the web."""
    
    route_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system),
            ("human", "{question}"),
        ]
    )
    
    question_router = route_prompt | primary_llm.with_structured_output(RouteQuery)
    source = question_router.invoke({"question": question})
    
    if source.datasource == "direct_llm":
        print("---ROUTE: DIRECT LLM---")
        return "direct_llm"
    elif source.datasource == "web_search":
        print("---ROUTE: WEB SEARCH---")
        return "web_search"
    else:
        print("---ROUTE: VECTORSTORE---")
        return "vectorstore"

def decide_to_generate(state: GraphState):
    """
    Determines whether to generate an answer, or re-generate a question for web search.
    """
    print("---EDGE: ASSESS GRADED DOCUMENTS---")
    web_search = state.get("web_search")
    loop_count = state.get("loop_count", 0)
    
    # Failsafe against infinite loops
    if loop_count >= 3:
        print("---MAX LOOPS REACHED: FORCING GENERATION---")
        return "generate"
        
    if web_search.lower() == "yes":
        print("---DECISION: DOCUMENTS IRRELEVANT, ROUTE TO TRANSFORM QUERY / WEB SEARCH---")
        return "transform_query"
    else:
        print("---DECISION: DOCUMENTS RELEVANT, ROUTE TO GENERATE---")
        return "generate"

def grade_generation_v_documents_and_question(state: GraphState):
    """
    Determines whether the generation is grounded in the document and answers the question.
    """
    print("---EDGE: CHECK HALLUCINATIONS AND ANSWER RESOLUTION---")
    question = state["question"]
    documents = state["documents"]
    generation = state["generation"]
    loop_count = state.get("loop_count", 0)

    # Failsafe against infinite loops
    if loop_count >= 3:
        print("---MAX LOOPS REACHED: ACCEPTING ANSWER---")
        return "useful"

    # Hallucination Grader
    hallucination_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", f"You are a grader assessing whether an LLM generation is grounded in / supported by a set of retrieved facts within the domain of: {DOMAIN_CONTEXT}. \n"
             "Give a binary score 'yes' or 'no'. 'Yes' means that the answer is grounded in / supported by the set of facts and remains within domain scope."),
            ("human", "Set of facts: \n\n {documents} \n\n LLM generation: {generation}"),
        ]
    )
    hallucination_grader = hallucination_prompt | primary_llm.with_structured_output(GradeHallucinations)
    
    docs_text = "\n\n".join(doc.page_content for doc in documents) if documents else "No retrieved context."
    score = hallucination_grader.invoke({"documents": docs_text, "generation": generation})
    
    if score.binary_score.lower() == "yes":
        print("---DECISION: GENERATION IS GROUNDED IN DOCUMENTS---")
        
        # Answer Grader
        answer_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", f"You are a grader assessing whether an answer addresses / resolves a question within the domain of: {DOMAIN_CONTEXT} \n"
                 "Give a binary score 'yes' or 'no'. 'Yes' means that the answer resolves the question accurately according to domain knowledge."),
                ("human", "User question: \n\n {question} \n\n LLM generation: {generation}"),
            ]
        )
        answer_grader = answer_prompt | primary_llm.with_structured_output(GradeAnswer)
        answer_score = answer_grader.invoke({"question": question, "generation": generation})
        
        if answer_score.binary_score.lower() == "yes":
            print("---DECISION: GENERATION ADDRESSES QUESTION---")
            return "useful"
        else:
            print("---DECISION: GENERATION DOES NOT ADDRESS QUESTION, RE-WRITING QUERY---")
            return "not useful"
    else:
        print("---DECISION: GENERATION IS NOT GROUNDED (HALLUCINATION), RE-WRITING QUERY---")
        return "not supported"
