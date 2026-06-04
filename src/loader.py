from langchain_community.document_loaders import PyPDFDirectoryLoader

def load_documents():
    loader = PyPDFDirectoryLoader("data/papers")
    documents = loader.load()

    print(f"Loaded {len(documents)} pages")

    return documents