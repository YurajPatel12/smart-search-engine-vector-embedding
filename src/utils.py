import os
import time
import csv
import pandas as pd
from contextlib import contextmanager

def create_required_folders():
    for d in ['artifacts', 'results', 'data', 'screenshots']:
        if not os.path.exists(d):
            os.makedirs(d)

@contextmanager
def timer():
    start = time.time()
    yield
    end = time.time()
    print(f"Elapsed: {(end-start)*1000:.2f} ms")

def format_score(s: float) -> str:
    return f"{s:.4f}"

def log_search(method: str, query: str, k: int, results):
    path = os.path.join('results', 'search_logs.csv')
    header = not os.path.exists(path)
    row = {
        'method': method,
        'query': query,
        'k': k,
        'time_ms': results.get('time_ms', None)
    }
    with open(path, 'a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if header:
            writer.writeheader()
        writer.writerow(row)

def safe_read_csv(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"CSV not found: {path}")
    return pd.read_csv(path)

def display_result_card(rank, title, category, content, score, method, time_ms):
    import streamlit as st
    preview_text = content[:340] + ('...' if len(content) > 340 else '')
    top_class = ' top-result' if rank == 1 else ''
    st.markdown(
        f"<div class='result-card{top_class}'>"
        f"<div class='title'>{rank}. {title}</div>"
        f"<span class='badge'>{category}</span>"
        f"<div class='meta'><strong>{method} score:</strong> {format_score(score)} &middot; <strong>Search time:</strong> {time_ms:.0f} ms</div>"
        f"<div class='preview'>{preview_text}</div>"
        f"</div>",
        unsafe_allow_html=True,
    )
    st.markdown('---')
