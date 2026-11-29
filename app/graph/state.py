from typing import TypedDict, List
from langchain_core.documents import Document

class GraphState(TypedDict):
    question: str
    search_query: str
    generation: str
    documents: List[Document]
    grade: str
    retries: int