from langgraph.graph import StateGraph, END
from app.graph.state import GraphState
from app.graph.nodes import retrieve, generate, grade_documents, transform_query, fallback

MAX_RETRIES = 2

workflow = StateGraph(GraphState)

workflow.add_node("retrieve", retrieve)
workflow.add_node("generate", generate)
workflow.add_node("grade_documents", grade_documents)
workflow.add_node("transform_query", transform_query)
workflow.add_node("fallback", fallback)

workflow.set_entry_point("retrieve")

workflow.add_edge("retrieve", "generate")
workflow.add_edge("generate", "grade_documents")
workflow.add_edge("transform_query", "retrieve")
workflow.add_edge("fallback", END)

def decide_next_step(state):
    if state["grade"] == "useful":
        return END
    elif state.get("retries", 0) >= MAX_RETRIES:
        return "fallback"
    else:
        return "transform_query"

workflow.add_conditional_edges(
    "grade_documents",
    decide_next_step,
    {
        END: END,
        "transform_query": "transform_query",
        "fallback": "fallback"
    }
)

app = workflow.compile()