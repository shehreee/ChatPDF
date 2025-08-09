# Advanced RAG PDF Chatbot (multi-document)

Small demo that implements a Retrieval-Augmented Generation (RAG) pipeline
for PDFs using OpenAI embeddings + ChatCompletion + FAISS.

## Files
- `app.py`        Streamlit UI + chat glue
- `vectorstore.py` Embedding, FAISS index, metadata, persistence
- `utils.py`       PDF extraction helper
- `requirements.txt`

## Setup
1. Create a virtual env and install:
   ```bash
   pip install -r requirements.txt
