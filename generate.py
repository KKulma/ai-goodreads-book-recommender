import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from retrieve import retrieve_documents

load_dotenv()

def generate_recommendation(query: str):
    """
    Generate a book recommendation based on the user's query and retrieved context.
    """
    if "OPENAI_API_KEY" not in os.environ:
        raise ValueError("OPENAI_API_KEY environment variable not set.")

    # 1. Retrieve relevant documents
    docs = retrieve_documents(query, k=5)
    
    # 2. Format context
    context_text = "\n\n".join([doc.page_content for doc in docs])
    
    # 3. Setup LLM and Prompt
    llm = ChatOpenAI(model="gpt-4.1-nano", temperature=0.7)
    
    template = """You are a helpful book recommendation assistant.
    Use the following pieces of retrieved context to recommend books to the user based on their query.
    The context contains books from the user's library (read, to-read, etc.) with their ratings and reviews.
    
    If the user asks for a recommendation, prioritize books they haven't read yet (e.g., on 'to-read' shelf) 
    or suggest new books similar to highly rated ones in their library.
    
    If the context doesn't contain enough information to answer the question, say so, but try to provide a general recommendation based on the authors/genres present.
    
    Context:
    {context}
    
    User Query: {query}
    
    Recommendation:"""
    
    prompt = ChatPromptTemplate.from_template(template)
    output_parser = StrOutputParser()
    
    chain = prompt | llm | output_parser
    
    # 4. Generate response
    response = chain.invoke({"context": context_text, "query": query})
    return response

if __name__ == "__main__":
    test_query = "Suggest a good sci-fi book I haven't read yet."
    print(f"Query: {test_query}")
    print("-" * 50)
    result = generate_recommendation(test_query)
    print(result)
