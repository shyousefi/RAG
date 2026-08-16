# RAG System with Ollama + ChromaDB

A modular Retrieval-Augmented Generation (RAG) system built with Python, Streamlit, LangChain, and local Ollama models.

This version includes **Query Rewriting**, **Conversation Memory**, and **Reranking** for higher quality answers.

## How RAG Works (Current Pipeline)

1. **Document Loading & Chunking**  
   All PDFs in the `data/` folder are loaded and split into smaller chunks using `RecursiveCharacterTextSplitter` (chunk size = 800, overlap = 100).

2. **Embedding**  
   Each chunk is converted into a vector using the `nomic-embed-text` model via Ollama.

3. **Vector Storage**  
   Chunks and embeddings are stored persistently in **ChromaDB**.

4. **Query Processing (History-Aware)**  
   - The system looks at the chat history.
   - Rewrites the user question into a clear, standalone query (resolves pronouns and context).

5. **Retrieval**  
   - The rewritten query is embedded.
   - The system retrieves the top candidates from ChromaDB.

6. **Reranking**  
   - Retrieved documents are re-scored using **FlashRank**.
   - Only the most relevant documents are kept for the final answer.

7. **Generation**  
   - The best documents + chat history + user question are sent to the LLM (`llama3.2:1b`).
   - The model generates an answer based on the provided context.

## Features

- Load multiple PDFs from `data/` folder
- Automatic text splitting and embedding
- Persistent vector database with ChromaDB
- **Conversation Memory** (remembers previous messages)
- **Query Rewriting** (history-aware)
- **Reranking** with FlashRank for better relevance
- Clean Streamlit chat interface
- Fully modular code structure
- Runs completely locally (no API keys needed)

## Tech Stack

- **LLM**: Ollama (`llama3.2:1b-instruct-fp16`)
- **Embedding**: Ollama (`nomic-embed-text`)
- **Reranker**: FlashRank
- **Vector Store**: ChromaDB
- **Framework**: LangChain + Streamlit
- **Documents**: PyPDF

## Setup
```bash
# 1. Clone the repo
git clone https://github.com/shyousefi/RAG.git

# 2. Create environment
python -m venv venv
source venv/bin/activate    # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Pull required Ollama models
ollama pull nomic-embed-text:latest
ollama pull llama3.2:1b-instruct-fp16

# 5. Put your English PDF files inside the data/ folder

# 6. Run the app
streamlit run app.py
