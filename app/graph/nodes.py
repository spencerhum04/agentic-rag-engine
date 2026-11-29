from typing import Literal
from pydantic import BaseModel, Field
from app.graph.state import GraphState
from app.db.postgres import vector_store
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

FALLBACK_ANSWER = "I couldn't find a reliable answer to that in the documents."

class GradeAnswer(BaseModel):
    binary_score: Literal["yes", "no"] = Field(
        description="'yes' if every claim in the answer is supported by the context, otherwise 'no'"
    )

grader_llm = llm.with_structured_output(GradeAnswer)

def format_docs(docs):
    return "\n\n".join([doc.page_content for doc in docs])

def retrieve(state: GraphState):
    print("---RETRIEVE---")
    # Use the rewritten query on retries, the original question on the first pass
    query = state.get("search_query") or state["question"]

    docs = vector_store.similarity_search(query, k=2)

    return {"documents": docs}

def generate(state: GraphState):
    print("---GENERATE---")
    question = state["question"]
    docs = state["documents"]

    context = format_docs(docs)

    prompt = f"""You are a helpful assistant. Use the context below to answer the question.
    If the answer is not in the context, say "I don't know".

    Context: {context}

    Question: {question}
    """

    response = llm.invoke(prompt)

    return {"generation": response.content}

def grade_documents(state: GraphState):
    print("---CHECK HALLUCINATIONS---")
    question = state["question"]
    generation = state["generation"]
    context = format_docs(state["documents"])

    grader_prompt = f"""You are a grader checking whether an answer is grounded in the provided context.

    Context: {context}

    User Question: {question}
    System Answer: {generation}

    Answer 'yes' only if every factual claim in the answer is directly supported by the context.
    Answer 'no' if the answer contains any claim that is not in the context.
    An answer of "I don't know" counts as 'yes' when the context does not contain the answer."""

    score = grader_llm.invoke(grader_prompt).binary_score

    if score == "yes":
        return {"grade": "useful"}
    else:
        return {"grade": "not useful"}

def transform_query(state: GraphState):
    print("---TRANSFORM QUERY---")
    question = state["question"]
    previous_query = state.get("search_query") or question

    rewrite_prompt = f"""The search query below did not retrieve documents that support a good answer.
    Rewrite it to better match the wording of a company policy handbook.
    Return only the new search query.

    Original question: {question}
    Previous search query: {previous_query}"""

    new_query = llm.invoke(rewrite_prompt).content

    return {"search_query": new_query, "retries": state.get("retries", 0) + 1}

def fallback(state: GraphState):
    print("---FALLBACK---")
    return {"generation": FALLBACK_ANSWER}