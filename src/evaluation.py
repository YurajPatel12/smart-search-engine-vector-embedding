import os
import pandas as pd
import time
from . import vector_search, keyword_search, embedding_engine, text_preprocessing
import numpy as np

TEST_QUERIES_PATH = os.path.join('data', 'test_queries.csv')

def load_test_queries():
    if not os.path.exists(TEST_QUERIES_PATH):
        raise FileNotFoundError('test_queries.csv not found in data folder')
    return pd.read_csv(TEST_QUERIES_PATH)

def calculate_top1_accuracy(results_categories, expected_category):
    return 1 if results_categories and results_categories[0] == expected_category else 0

def calculate_top3_accuracy(results_categories, expected_category):
    return 1 if expected_category in results_categories[:3] else 0

def evaluate_semantic_search(index, model, queries, metadata_df, k=3):
    times = []
    top1 = []
    top3 = []
    for _, row in queries.iterrows():
        q = row['query']
        exp = row['expected_category']
        q_emb = embedding_engine.generate_embeddings(model, [q])
        q_emb = embedding_engine.normalize_embeddings(q_emb)
        res = vector_search.semantic_search(index, q_emb, k=k)
        times.append(res['time_ms'])
        cats = [metadata_df.iloc[int(i)]['category'] for i in res['indices'][0]]
        top1.append(calculate_top1_accuracy(cats, exp))
        top3.append(calculate_top3_accuracy(cats, exp))
    return {
        'avg_time_ms': float(np.mean(times)),
        'top1_acc': float(np.mean(top1)),
        'top3_acc': float(np.mean(top3))
    }

def evaluate_keyword_search(vectorizer, tfidf_matrix, queries, df, k=3):
    times = []
    top1 = []
    top3 = []
    for _, row in queries.iterrows():
        q = row['query']
        exp = row['expected_category']
        res = keyword_search.keyword_search(vectorizer, tfidf_matrix, q, df, k=k)
        times.append(res['time_ms'])
        cats = [r['category'] for r in res['results']]
        top1.append(calculate_top1_accuracy(cats, exp))
        top3.append(calculate_top3_accuracy(cats, exp))
    return {
        'avg_time_ms': float(np.mean(times)),
        'top1_acc': float(np.mean(top1)),
        'top3_acc': float(np.mean(top3))
    }

def run_full_evaluation():
    queries = load_test_queries()
    # load data and artifacts
    if not os.path.exists('artifacts/metadata.csv') or not os.path.exists('artifacts/embeddings.npy'):
        raise FileNotFoundError('Artifacts missing. Build the FAISS index first.')
    metadata = pd.read_csv('artifacts/metadata.csv')
    embeddings = np.load('artifacts/embeddings.npy')
    index = vector_search.build_faiss_index(embeddings)
    model = embedding_engine.load_embedding_model()
    # keyword setup
    vectorizer, tfidf_matrix = keyword_search.build_tfidf_index(metadata)

    sem_metrics = evaluate_semantic_search(index, model, queries, metadata, k=3)
    key_metrics = evaluate_keyword_search(vectorizer, tfidf_matrix, queries, metadata, k=3)

    summary = {
        'semantic_avg_time_ms': sem_metrics['avg_time_ms'],
        'keyword_avg_time_ms': key_metrics['avg_time_ms'],
        'semantic_top1_acc': sem_metrics['top1_acc'],
        'semantic_top3_acc': sem_metrics['top3_acc'],
        'keyword_top1_acc': key_metrics['top1_acc'],
        'keyword_top3_acc': key_metrics['top3_acc'],
    }
    df = pd.DataFrame([summary])
    if not os.path.exists('results'):
        os.makedirs('results')
    df.to_csv('results/evaluation_results.csv', index=False)
    return summary

def save_evaluation_results(df, path='results/evaluation_results.csv'):
    df.to_csv(path, index=False)
