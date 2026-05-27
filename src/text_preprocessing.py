import re
import pandas as pd
from math import ceil

def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ''
    text = text.replace('\r', ' ').replace('\n', ' ').strip()
    text = re.sub('\s+', ' ', text)
    return text

def combine_searchable_text(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['title'] = df['title'].fillna('').astype(str)
    df['category'] = df['category'].fillna('').astype(str)
    df['content'] = df['content'].fillna('').astype(str)
    df['search_text'] = (df['title'] + ' | ' + df['category'] + ' | ' + df['content']).apply(clean_text)
    return df

def chunk_text(text: str, chunk_size: int = 250, overlap: int = 50):
    words = text.split()
    if len(words) <= chunk_size:
        return [text]
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = ' '.join(words[start:end])
        chunks.append(chunk)
        if end == len(words):
            break
        start = end - overlap
    return chunks
