from src.loader import load_documents
from src.chunker import split_documents
from src.vectorstore import create_vector_store

documents = load_documents()

chunks = split_documents(documents)

create_vector_store(chunks)

print("Index built successfully")