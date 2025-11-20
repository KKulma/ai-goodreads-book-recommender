# AI Book Recommender

A RAG-based (Retrieval-Augmented Generation) book recommendation system that uses your Goodreads library to suggest your next read.

## Features

- **Personalized Recommendations**: Uses your reading history (ratings, reviews, shelves) to find books you'll love.
- **RAG Architecture**: Retrieves relevant context from your library using vector search (ChromaDB) before generating a response with OpenAI.
- **Cost-Effective**: Configured to use the efficient `gpt-4.1-nano` model.
- **Interactive UI**: Built with Streamlit for a clean, chat-like experience.

## Setup

1.  **Clone the repository** (if applicable).
2.  **Install dependencies**:
    ```bash
    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    ```
3.  **Configure Environment**:
    Create a `.env` file in the root directory:
    ```env
    OPENAI_API_KEY=your_api_key_here
    ```

## Usage

### 1. Ingest Data
First, load your Goodreads export CSV into the vector database:
```bash
python ingest_data.py --file goodreads_library_export.csv
```
This creates a local `./chroma_db` directory containing the embeddings.

### 2. Run the App
Start the Streamlit interface:
```bash
streamlit run app.py
```
Open your browser to the provided URL (usually `http://localhost:8501`) and start chatting!

## Tech Stack

- **LangChain**: For orchestration and RAG flow.
- **ChromaDB**: Local vector store for document retrieval.
- **OpenAI**: Embeddings and LLM (`gpt-4.1-nano`).
- **Streamlit**: Web interface.
