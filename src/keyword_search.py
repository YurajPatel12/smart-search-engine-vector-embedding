import time
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
import numpy as np

def build_tfidf_index(df):
    texts = (df['title'].fillna('') + ' ' + df['content'].fillna('')).tolist()
    vectorizer = TfidfVectorizer(stop_words='english')
    tfidf_matrix = vectorizer.fit_transform(texts)
    return vectorizer, tfidf_matrix

def keyword_search(vectorizer, tfidf_matrix, query: str, df, k: int = 5):
    start = time.time()
    q_vec = vectorizer.transform([query])
    cosine_similarities = linear_kernel(q_vec, tfidf_matrix).flatten()
    top_idx = np.argsort(-cosine_similarities)[:k]
    results = []
    for rank, idx in enumerate(top_idx, start=1):
        results.append({
            'rank': rank,
            'idx': int(idx),
            'title': df.iloc[idx]['title'],
            'category': df.iloc[idx]['category'],
            'content': df.iloc[idx]['content'],
            'score': float(cosine_similarities[idx])
        })
    end = time.time()
    time_ms = int((end - start) * 1000)
    return {'results': results, 'time_ms': time_ms}
