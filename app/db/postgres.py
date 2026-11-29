import os
from dotenv import load_dotenv
load_dotenv()

from langchain_postgres import PGVector
from langchain_openai import OpenAIEmbeddings

# Connect to the Docker database (mapped to 5433 so it doesn't clash with a local Postgres on 5432)
connection = os.getenv("DATABASE_URL", "postgresql+psycopg://admin:password@localhost:5433/vector_db")
collection_name = "company_docs"

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

vector_store = PGVector(
    embeddings=embeddings,
    collection_name=collection_name,
    connection=connection,
    use_jsonb=True,
)