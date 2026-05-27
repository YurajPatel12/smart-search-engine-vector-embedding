import numpy as np
import streamlit as st
from sentence_transformers import SentenceTransformer

@st.cache_resource
def load_embedding_model(model_name: str = 'sentence-transformers/all-MiniLM-L6-v2'):
    model = SentenceTransformer(model_name)
    return model

def generate_embeddings(model, texts):
    embeddings = model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
    return np.array(embeddings)

def normalize_embeddings(embeddings: np.ndarray):
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return embeddings / norms
