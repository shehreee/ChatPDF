# vectorstore.py
import os
import pickle
import numpy as np
import faiss
import openai
from typing import List, Dict

openai.api_key = os.getenv("OPENAI_API_KEY")

# Simple chunker with overlap (by words)
def chunk_text(text: str, chunk_size=200, overlap=50) -> List[str]:
    words = text.split()
    chunks = []
    i = 0
    n = len(words)
    while i < n:
        chunk = words[i:i+chunk_size]
        chunks.append(" ".join(chunk))
        i += chunk_size - overlap
    return chunks

class VectorStore:
    def __init__(self, path="vs_store", embedding_model="text-embedding-3-small"):
        self.path = path
        self.embedding_model = embedding_model
        self.index = None
        self.dim = None
        self.chunks = []       # list of texts
        self.metadatas = []    # list of dicts: {'source':..., 'page':...}
        os.makedirs(self.path, exist_ok=True)

    def _get_embedding(self, text: str) -> List[float]:
        resp = openai.Embedding.create(model=self.embedding_model, input=text)
        return resp["data"][0]["embedding"]

    def add_document(self, pages: List[str], source: str, chunk_size=200, overlap=50):
        """
        pages: list of page texts (strings)
        source: filename or identifier
        """
        for page_num, page_text in enumerate(pages, start=1):
            if not page_text or page_text.strip() == "":
                continue
            page_chunks = chunk_text(page_text, chunk_size=chunk_size, overlap=overlap)
            for ch in page_chunks:
                self.chunks.append(ch)
                self.metadatas.append({"source": source, "page": page_num})

        # build index if enough
        if len(self.chunks) > 0:
            self._build_index()  # incremental rebuild (simple approach)

    def _build_index(self):
        # compute embeddings for all chunks
        embeddings = [self._get_embedding(c) for c in self.chunks]
        arr = np.array(embeddings).astype("float32")
        self.dim = arr.shape[1]
        self.index = faiss.IndexFlatL2(self.dim)
        self.index.add(arr)

    def similarity_search(self, query: str, top_k=3) -> List[Dict]:
        if self.index is None or self.index.ntotal == 0:
            return []
        q_emb = np.array([self._get_embedding(query)]).astype("float32")
        D, I = self.index.search(q_emb, top_k)
        results = []
        for idx in I[0]:
            if idx < len(self.chunks):
                results.append({
                    "text": self.chunks[idx],
                    "source": self.metadatas[idx]["source"],
                    "page": self.metadatas[idx]["page"],
                })
        return results

    def save(self):
        # save chunks and metadatas
        with open(os.path.join(self.path, "chunks.pkl"), "wb") as f:
            pickle.dump(self.chunks, f)
        with open(os.path.join(self.path, "metas.pkl"), "wb") as f:
            pickle.dump(self.metadatas, f)
        # save FAISS index
        if self.index is not None:
            faiss.write_index(self.index, os.path.join(self.path, "index.faiss"))

    def load(self):
        try:
            with open(os.path.join(self.path, "chunks.pkl"), "rb") as f:
                self.chunks = pickle.load(f)
            with open(os.path.join(self.path, "metas.pkl"), "rb") as f:
                self.metadatas = pickle.load(f)
            idx_file = os.path.join(self.path, "index.faiss")
            if os.path.exists(idx_file):
                self.index = faiss.read_index(idx_file)
                self.dim = self.index.d
            return True
        except Exception as e:
            print("Load error:", e)
            return False

    def count(self):
        return len(self.chunks)
