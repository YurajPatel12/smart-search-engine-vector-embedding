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
    st.markdown(f"**{rank}. {title}**  ")
    st.markdown(f"- **Category:** {category}  ")
    st.markdown(f"- **{method} Similarity Score:** {format_score(score)}  ")
    st.markdown(f"- **Search time (ms):** {time_ms}  ")
    st.markdown(f"- **Preview:** {content[:400]}{'...' if len(content)>400 else ''}")
    st.markdown('---')
