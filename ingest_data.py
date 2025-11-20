import os
import pandas as pd
from dotenv import load_dotenv

load_dotenv()
from langchain_community.document_loaders import DataFrameLoader
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

# Check for API key
if "OPENAI_API_KEY" not in os.environ:
    print("Error: OPENAI_API_KEY environment variable not set.")
    print("Please set it with: export OPENAI_API_KEY='your-key-here'")
    exit(1)

import argparse

def ingest_data():
    parser = argparse.ArgumentParser(description='Ingest Goodreads data into ChromaDB.')
    parser.add_argument('--file', type=str, default="goodreads_library_export.csv", help='Path to the Goodreads export CSV file')
    args = parser.parse_args()

    print("Loading data...")
    csv_path = args.file
    if not os.path.exists(csv_path):
        print(f"Error: {csv_path} not found.")
        return

    df = pd.read_csv(csv_path)
    
    # Select relevant columns
    # 'Book Id', 'Title', 'Author', 'My Rating', 'Average Rating', 'Publisher', 'Number of Pages', 'Year Published', 'Original Publication Year', 'Date Read', 'Date Added', 'Bookshelves', 'My Review'
    
    # Fill NaN values for cleaner text
    df['My Review'] = df['My Review'].fillna('')
    df['Bookshelves'] = df['Bookshelves'].fillna('')
    
    # Create a text representation for embedding
    # We want the model to understand the user's preferences based on their ratings and reviews.
    # We also want it to know about books they want to read ('to-read' shelf).
    
    documents = []
    for index, row in df.iterrows():
        # Construct the content to be embedded
        content = f"Title: {row['Title']}\n"
        content += f"Author: {row['Author']}\n"
        content += f"My Rating: {row['My Rating']}\n"
        if row['My Review']:
            content += f"My Review: {row['My Review']}\n"
        content += f"Shelves: {row['Exclusive Shelf']} {row['Bookshelves']}\n"
        content += f"Average Rating: {row['Average Rating']}\n"
        
        # Metadata for filtering/retrieval
        metadata = {
            "title": row['Title'],
            "author": row['Author'],
            "rating": row['My Rating'],
            "shelf": row['Exclusive Shelf'],
            "book_id": row['Book Id']
        }
        
        documents.append(Document(page_content=content, metadata=metadata))

    print(f"Created {len(documents)} documents.")

    print("Initializing Vector Store...")
    embeddings = OpenAIEmbeddings()
    
    # Persist directory
    persist_directory = "./chroma_db"
    
    # Create and persist the vector store
    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=persist_directory
    )
    
    print(f"Vector store created at {persist_directory}")

if __name__ == "__main__":
    ingest_data()
