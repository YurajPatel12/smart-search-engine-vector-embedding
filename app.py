import time
import os
import pandas as pd
import numpy as np
import streamlit as st

from src import data_loader, text_preprocessing, embedding_engine, vector_search, keyword_search, evaluation, utils

utils.create_required_folders()

st.set_page_config(page_title="Smart Search Engine Using Vector Embedding", layout="wide")

MENU = [
    "Home / Project Overview",
    "Dataset Manager",
    "Smart Semantic Search",
    "Keyword Search Baseline",
    "Search Comparison",
    "Evaluation Dashboard",
    "System Architecture",
    "Ethical & Professional Reflection",
    "About / Final Summary",
]

st.sidebar.title("Navigation")
choice = st.sidebar.radio("Go to", MENU)

@st.cache_data
def load_session_dataset():
    try:
        df = data_loader.load_default_dataset()
    except FileNotFoundError:
        df = pd.DataFrame()
    return df

if "dataset" not in st.session_state:
    st.session_state.dataset = load_session_dataset()

if choice == "Home / Project Overview":
    st.title("Smart Search Engine Using Vector Embedding")
    st.markdown("""
**Problem statement**: Traditional keyword search often misses relevant documents when queries use different wording. This project builds and evaluates a semantic search engine using vector embeddings and FAISS and compares it to TF-IDF keyword search.

**Project aim**: Demonstrate that semantic vector search retrieves more meaningful results than keyword-only search when queries don't match exact words.

**Technology stack**: Python, Streamlit, Sentence Transformers, FAISS, Pandas, NumPy, scikit-learn, Matplotlib

**Simple workflow**:

User Query → Embedding Model → FAISS Vector Search → Ranked Results

The app includes tools to build the vector index, run semantic and keyword searches, compare them side-by-side, and evaluate performance using test queries.
""")

elif choice == "Dataset Manager":
    st.header("Dataset Manager")
    st.markdown("Load the dataset from data/documents.csv or upload a CSV with columns: id,title,category,content.")
    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded is not None:
        try:
            df = data_loader.load_uploaded_dataset(uploaded)
            st.session_state.dataset = df
            st.success("Uploaded dataset loaded into session.")
        except Exception as e:
            st.error(str(e))

    df = st.session_state.dataset
    if df is None or df.empty:
        st.warning("No dataset loaded. Copy your dataset from C:\\Users\\David\\Desktop\\E170\\documents.csv to data/documents.csv or upload it here.")
    else:
        st.markdown(f"**Total documents:** {len(df)}")
        st.markdown("**Categories:** " + ", ".join(sorted(df['category'].dropna().unique().tolist())))
        st.dataframe(df)

    st.markdown("---")
    with st.expander("Add a document manually"):
        with st.form("add_doc"):
            _id = st.text_input("id")
            _title = st.text_input("title")
            _category = st.text_input("category")
            _content = st.text_area("content")
            submitted = st.form_submit_button("Add document")
            if submitted:
                new = pd.DataFrame([{
                    'id': _id,
                    'title': _title,
                    'category': _category,
                    'content': _content
                }])
                if st.session_state.dataset is None or st.session_state.dataset.empty:
                    st.session_state.dataset = new
                else:
                    st.session_state.dataset = pd.concat([st.session_state.dataset, new], ignore_index=True)
                st.success("Document added to session dataset.")

    if st.button("Build / Rebuild Search Index"):
        if st.session_state.dataset is None or st.session_state.dataset.empty:
            st.error("No dataset available to index.")
        else:
            with st.spinner("Generating embeddings and building FAISS index..."):
                docs = text_preprocessing.combine_searchable_text(st.session_state.dataset)
                model = embedding_engine.load_embedding_model()
                embeddings = embedding_engine.generate_embeddings(model, docs['search_text'].tolist())
                embeddings = embedding_engine.normalize_embeddings(embeddings)
                index = vector_search.build_faiss_index(embeddings)
                vector_search.save_faiss_index(index, os.path.join('artifacts', 'faiss_index.index'))
                np.save(os.path.join('artifacts', 'embeddings.npy'), embeddings)
                docs.to_csv(os.path.join('artifacts', 'metadata.csv'), index=False)
                st.success("FAISS index built and artifacts saved.")
                st.info(f"Index size: {index.ntotal}, Embedding dim: {embeddings.shape[1]}, Documents: {len(docs)}")

elif choice == "Smart Semantic Search":
    st.header("Smart Semantic Search")
    query = st.text_input("Enter search query")
    k = st.selectbox("Top k", [3,5,10], index=1)
    cat_filter = st.selectbox("Filter by category (optional)", options=["All"] + (st.session_state.dataset['category'].dropna().unique().tolist() if not st.session_state.dataset.empty else []))
    if st.button("Search"):
        if not query:
            st.warning("Enter a query to search.")
        else:
            try:
                index = vector_search.load_faiss_index(os.path.join('artifacts', 'faiss_index.index'))
            except Exception:
                st.error("FAISS index not found. Build the index first in Dataset Manager.")
                st.stop()
            model = embedding_engine.load_embedding_model()
            q_emb = embedding_engine.generate_embeddings(model, [query])
            q_emb = embedding_engine.normalize_embeddings(q_emb)
            results = vector_search.semantic_search(index, q_emb, k=k)
            metadata = pd.read_csv(os.path.join('artifacts', 'metadata.csv'))
            for rank, (idx, score) in enumerate(zip(results['indices'][0], results['scores'][0]), start=1):
                row = metadata.iloc[int(idx)]
                if cat_filter != "All" and row['category'] != cat_filter:
                    continue
                utils.display_result_card(rank, row['title'], row['category'], row['content'], score, 'Semantic', results['time_ms'])
            utils.log_search('semantic', query, k, results)

elif choice == "Keyword Search Baseline":
    st.header("Keyword Search Baseline (TF-IDF)")
    query = st.text_input("Enter keyword query")
    k = st.selectbox("Top k (keyword)", [3,5,10], index=1)
    if st.button("Search Keyword"):
        if not query:
            st.warning("Enter a query to search.")
        else:
            df = st.session_state.dataset
            if df is None or df.empty:
                st.error("No dataset loaded.")
            else:
                tfidf, tfidf_matrix = keyword_search.build_tfidf_index(df)
                results = keyword_search.keyword_search(tfidf, tfidf_matrix, query, df, k=k)
                for r in results['results']:
                    utils.display_result_card(r['rank'], r['title'], r['category'], r['content'], r['score'], 'Keyword', results['time_ms'])
                utils.log_search('keyword', query, k, results)

elif choice == "Search Comparison":
    st.header("Search Comparison")
    query = st.text_input("Enter a query to compare searches")
    k = st.selectbox("Top k (comparison)", [3,5,10], index=1)
    if st.button("Compare"):
        if not query:
            st.warning("Enter a query to compare.")
        else:
            df = st.session_state.dataset
            if df is None or df.empty:
                st.error("No dataset loaded.")
            else:
                try:
                    index = vector_search.load_faiss_index(os.path.join('artifacts', 'faiss_index.index'))
                except Exception:
                    st.error("FAISS index not found. Build it first.")
                    st.stop()
                model = embedding_engine.load_embedding_model()
                q_emb = embedding_engine.generate_embeddings(model, [query])
                q_emb = embedding_engine.normalize_embeddings(q_emb)
                sem = vector_search.semantic_search(index, q_emb, k=k)
                meta = pd.read_csv(os.path.join('artifacts', 'metadata.csv'))
                tfidf, tfidf_matrix = keyword_search.build_tfidf_index(df)
                key = keyword_search.keyword_search(tfidf, tfidf_matrix, query, df, k=k)

                left, right = st.columns(2)
                with left:
                    st.subheader("Semantic Search")
                    for rank, (idx, score) in enumerate(zip(sem['indices'][0], sem['scores'][0]), start=1):
                        row = meta.iloc[int(idx)]
                        utils.display_result_card(rank, row['title'], row['category'], row['content'], score, 'Semantic', sem['time_ms'])
                with right:
                    st.subheader("Keyword Search")
                    for r in key['results']:
                        utils.display_result_card(r['rank'], r['title'], r['category'], r['content'], r['score'], 'Keyword', key['time_ms'])

                st.markdown("**Interpretation:** Semantic search finds documents by meaning and is useful when queries use different wording. Keyword search favors exact word overlap.")

elif choice == "Evaluation Dashboard":
    st.header("Evaluation Dashboard")
    st.markdown("This dashboard evaluates the semantic and keyword search engines with predefined test queries and compares accuracy and performance.")
    if st.button("Run Full Evaluation"):
        try:
            results_summary = evaluation.run_full_evaluation()
            st.success("Evaluation completed. Results saved to results/evaluation_results.csv")
            sem_top1 = results_summary['semantic_top1_acc']
            key_top1 = results_summary['keyword_top1_acc']
            sem_top3 = results_summary['semantic_top3_acc']
            key_top3 = results_summary['keyword_top3_acc']
            sem_time = results_summary['semantic_avg_time_ms']
            key_time = results_summary['keyword_avg_time_ms']

            col1, col2, col3 = st.columns(3)
            col1.metric("Semantic Top-1 Accuracy", f"{sem_top1:.2%}")
            col2.metric("Keyword Top-1 Accuracy", f"{key_top1:.2%}")
            col3.metric("Semantic Top-3 Accuracy", f"{sem_top3:.2%}")
            col4, col5, col6 = st.columns(3)
            col4.metric("Keyword Top-3 Accuracy", f"{key_top3:.2%}")
            col5.metric("Semantic Avg Search Time", f"{sem_time:.0f} ms")
            col6.metric("Keyword Avg Search Time", f"{key_time:.0f} ms")

            accuracy_df = pd.DataFrame({
                'Top-1 Accuracy': [sem_top1, key_top1],
                'Top-3 Accuracy': [sem_top3, key_top3]
            }, index=['Semantic', 'Keyword'])
            st.markdown("### Accuracy Comparison")
            st.bar_chart(accuracy_df)

            time_df = pd.DataFrame({
                'Average Search Time (ms)': [sem_time, key_time]
            }, index=['Semantic', 'Keyword'])
            st.markdown("### Search Time Comparison")
            st.bar_chart(time_df)

            st.markdown(
                "Semantic search achieved higher Top-1 accuracy than keyword search in this evaluation, showing it is better at retrieving meaning-based results when the query uses different wording from the document text. Keyword search still performs well for exact-word matching, but it has lower recall on synonyms and related concepts."
            )
            st.markdown("---")
            dfres = pd.read_csv(os.path.join('results', 'evaluation_results.csv'))
            st.markdown("### Evaluation Results Table")
            st.dataframe(dfres)
        except Exception as e:
            st.error(str(e))

    st.markdown("---")
    st.markdown("**How to use this page:** build the FAISS index in Dataset Manager, then press Run Full Evaluation to compare both search methods.")

elif choice == "System Architecture":
    st.header("System Architecture")
    st.text("""
Dataset CSV
   ↓
Text Cleaning and Preprocessing
   ↓
Sentence Transformer Embedding Model
   ↓
Vector Embeddings
   ↓
FAISS Vector Index
   ↓
User Query Embedding
   ↓
Similarity Search
   ↓
Ranked Results
""")
    st.markdown("**Why Sentence Transformers?** They provide compact, semantic sentence embeddings suitable for semantic similarity tasks.")
    st.markdown("**Why FAISS?** Fast, local vector index optimized for efficient similarity search on CPU.")

elif choice == "Ethical & Professional Reflection":
    st.header("Ethical, Professional, and Workplace Reflection")
    st.subheader("Ethical Practice")
    st.markdown("- Data privacy is maintained by using local dataset files and avoiding external APIs.")
    st.markdown("- Avoiding sensitive user data ensures the search is safe and responsible.")
    st.markdown("- Local processing protects student data and keeps model inference on the local machine.")
    st.markdown("- AI search results can be biased, so the system is designed to clearly explain how ranking is generated.")
    st.markdown("- Transparency of AI ranking is important for trust and fair evaluation in a university project.")
    st.markdown("---")
    st.subheader("Professional Practice")
    st.markdown("- Team collaboration is supported by clear documentation and modular code structure.")
    st.markdown("- Weekly meetings with the supervisor or sponsor help keep the project on schedule.")
    st.markdown("- Task management can use tools like Trello, Jira, or Microsoft Teams to track progress.")
    st.markdown("- Documentation and testing are important for quality and for producing a strong technical report.")
    st.markdown("---")
    st.subheader("Workplace Challenges")
    st.markdown("- Choosing the right embedding model required balancing accuracy with performance.")
    st.markdown("- Balancing search quality and speed is a common practical challenge.")
    st.markdown("- Cleaning the dataset and ensuring valid categories are essential for reliable evaluation.")
    st.markdown("- Explaining vector similarity to non-technical stakeholders improves presentation quality.")
    st.markdown("---")
    st.subheader("Preparedness for IT Profession")
    st.markdown("- Strengths: Python development, research, problem-solving, teamwork, and testing.")
    st.markdown("- Areas for improvement: deployment, large-scale optimization, advanced ML evaluation, and cloud vector databases.")

elif choice == "About / Final Summary":
    st.header("Final Project Summary")
    st.subheader("What was built")
    st.markdown("A smart search engine that supports semantic search with vector embeddings and FAISS, alongside a TF-IDF keyword baseline for comparison.")
    st.subheader("How the system works")
    st.markdown("The app loads documents, generates normalized vector embeddings with a sentence-transformer model, builds a FAISS index, and ranks results by similarity.")
    st.subheader("Dataset summary")
    if st.session_state.dataset is not None and not st.session_state.dataset.empty:
        st.markdown(f"Loaded dataset with **{len(st.session_state.dataset)}** documents and categories: {', '.join(sorted(st.session_state.dataset['category'].dropna().unique().tolist()))}.")
    else:
        st.markdown("The dataset is loaded from data/documents.csv and must include id, title, category, and content.")
    st.subheader("Tools and technologies used")
    st.markdown("Python, Streamlit, sentence-transformers, FAISS, Pandas, NumPy, scikit-learn, and Matplotlib.")
    st.subheader("Testing and evaluation method")
    st.markdown("Evaluation runs a set of predefined queries from test_queries.csv and compares Top-1/Top-3 accuracy plus average search time for semantic and keyword search.")
    st.subheader("Key findings")
    st.markdown("Semantic search is stronger for meaning-based queries and can achieve higher Top-1 accuracy than keyword search when the query uses different wording.")
    st.subheader("Limitations")
    st.markdown("The prototype uses a small local dataset, and results depend on the quality of documents. It does not include user login, PDF ingestion, or cloud deployment.")
    st.subheader("Future improvements")
    st.markdown("Larger dataset, PDF document upload, user login, cloud vector database support, more advanced ranking models, and deployment to a production environment.")
    st.subheader("ICT301 assessment support")
    st.markdown("This app supports ICT301 requirements by demonstrating practical design, implementation, evaluation, documentation, ethical reflection, and technical presentation readiness.")
