import faiss
import numpy as np
import time
import os

def build_faiss_index(embeddings: np.ndarray):
    d = embeddings.shape[1]
    index = faiss.IndexFlatIP(d)
    index.add(embeddings)
    return index

def save_faiss_index(index, path: str):
    faiss.write_index(index, path)

def load_faiss_index(path: str):
    if not path or not os.path.exists(path):
        raise FileNotFoundError("FAISS index file not found")
    return faiss.read_index(path)

def semantic_search(index, query_embeddings: np.ndarray, k: int = 5):
    start = time.time()
    scores, indices = index.search(query_embeddings, k)
    end = time.time()
    time_ms = int((end - start) * 1000)
    return {'scores': scores, 'indices': indices, 'time_ms': time_ms}
