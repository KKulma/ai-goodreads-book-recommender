import os
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

load_dotenv()

def retrieve_documents(query: str, k: int = 5):
    """
    Retrieve relevant documents from the vector store based on the query.
    """
    if "OPENAI_API_KEY" not in os.environ:
        raise ValueError("OPENAI_API_KEY environment variable not set.")

    embeddings = OpenAIEmbeddings()
    persist_directory = "./chroma_db"
    
    vectorstore = Chroma(
        persist_directory=persist_directory,
        embedding_function=embeddings
    )
    
    # Search for similar documents
    docs = vectorstore.similarity_search(query, k=k)
    return docs

if __name__ == "__main__":
    # Test retrieval
    test_query = "sci-fi books with aliens"
    print(f"Searching for: {test_query}")
    results = retrieve_documents(test_query)
    for doc in results:
        print(f"- {doc.metadata.get('title')} by {doc.metadata.get('author')}")
