from langgraph.graph import END, StateGraph, START
from state import GraphState
from retriever import retrieve_node, web_search_node
from grader import grade_documents_node
from generator import generate_node, direct_llm_node, transform_query_node
from router import route_question, decide_to_generate, grade_generation_v_documents_and_question

def build_graph():
    """
    Builds and compiles the Anti-Gravity Adaptive RAG state graph.
    """
    workflow = StateGraph(GraphState)

    # ==========================================
    # DEFINE NODES
    # ==========================================
    workflow.add_node("web_search", web_search_node)  # web search
    workflow.add_node("retrieve", retrieve_node)  # retrieve
    workflow.add_node("grade_documents", grade_documents_node)  # grade documents
    workflow.add_node("generate", generate_node)  # generatae
    workflow.add_node("direct_llm", direct_llm_node)  # direct llm for trivial queries
    workflow.add_node("transform_query", transform_query_node)  # transform_query

    # ==========================================
    # DEFINE EDGES
    # ==========================================
    # Entry Point Router
    workflow.add_conditional_edges(
        START,
        route_question,
        {
            "web_search": "web_search",
            "vectorstore": "retrieve",
            "direct_llm": "direct_llm",
        },
    )

    # Direct LLM flow ends
    workflow.add_edge("direct_llm", END)

    # Retrieval flows to document grading
    workflow.add_edge("retrieve", "grade_documents")
    
    # Graded documents determine whether to generate or rewrite query for web search
    workflow.add_conditional_edges(
        "grade_documents",
        decide_to_generate,
        {
            "transform_query": "transform_query",
            "generate": "generate",
        },
    )

    # Transformed query flows to web search
    workflow.add_edge("transform_query", "web_search")
    
    # Web search flows back to generation
    workflow.add_edge("web_search", "generate")

    # Generation flows to hallucination/answer grading
    workflow.add_conditional_edges(
        "generate",
        grade_generation_v_documents_and_question,
        {
            "not supported": "transform_query", # Hallucination, rewrite and search
            "useful": END,                      # Good answer, terminate
            "not useful": "transform_query",    # Doesn't answer question, rewrite and search
        },
    )

    # Compile the graph
    app = workflow.compile()
    return app

# Initialize the compiled graph instance
anti_gravity_app = build_graph()

if __name__ == "__main__":
    # Test execution
    inputs = {"question": "Hi there! How are you doing?", "loop_count": 0}
    print(f"Testing direct LLM routing for: {inputs['question']}")
    for output in anti_gravity_app.stream(inputs):
        for key, value in output.items():
            print(f"Finished node: '{key}'")
    
    print("="*50)
    print("Final Generation:", value.get("generation"))
