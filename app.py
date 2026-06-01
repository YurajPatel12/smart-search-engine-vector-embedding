import time
import os
import pandas as pd
import numpy as np
import streamlit as st

from src import data_loader, text_preprocessing, embedding_engine, vector_search, keyword_search, evaluation, utils

utils.create_required_folders()

st.set_page_config(page_title="Smart Search Engine Using Vector Embedding", layout="wide")

def apply_custom_css():
    st.markdown(
        """
        <style>
        :root {
          --app-bg: #f8fafc;
          --card-bg: rgba(255,255,255,0.92);
          --text-primary: #0f172a;
          --text-secondary: #475569;
          --border: rgba(15,23,42,0.12);
          --accent: #4f46e5;
          --accent-strong: #4338ca;
          --accent-soft: rgba(79,70,229,0.12);
          --shadow: 0 18px 40px rgba(15,23,42,0.08);
        }
        body[data-theme="dark"] {
          --app-bg: #08142c;
          --card-bg: rgba(15,23,42,0.92);
          --text-primary: #e2e8f0;
          --text-secondary: #94a3b8;
          --border: rgba(148,163,184,0.24);
          --accent: #7c3aed;
          --accent-strong: #6d28d9;
          --accent-soft: rgba(124,58,237,0.20);
          --shadow: 0 18px 40px rgba(15,23,42,0.28);
        }
        .stApp, .main .block-container {
          background: var(--app-bg) !important;
          color: var(--text-primary) !important;
        }
        [data-testid="stSidebar"] {
          background: var(--app-bg) !important;
          color: var(--text-primary) !important;
          border-right: 3px solid var(--accent) !important;
          border-image: linear-gradient(to bottom, var(--accent-strong), var(--accent), transparent) 1 !important;
        }
        div.block-container {
          max-width: 1180px;
          padding: 1.8rem 2rem 2rem !important;
        }
        h1 { 
          font-size: 2.9rem !important; 
          margin-bottom: 1.5rem !important; 
          letter-spacing: -0.04em !important; 
          border-bottom: 3px solid transparent !important;
          border-image: linear-gradient(to right, var(--accent-strong), var(--accent-soft), transparent) 1 !important;
          padding-bottom: 0.6rem !important;
        }
        h2 { 
          font-size: 2rem !important; 
          margin-top: 1.4rem !important; 
          margin-bottom: 1.2rem !important; 
          border-bottom: 1px solid var(--border) !important;
          padding-bottom: 0.5rem !important;
        }
        h3 { font-size: 1.45rem !important; margin-top: 1.1rem !important; margin-bottom: 0.5rem !important; }
        p, li, span, label { color: var(--text-secondary) !important; line-height: 1.75 !important; }
        .section-card, .result-card, .sidebar-card, .summary-card, .metric-card {
          background: var(--card-bg) !important;
          border: 1px solid var(--border) !important;
          border-radius: 18px !important;
          padding: 1.2rem 1.3rem !important;
          margin-bottom: 1.3rem !important;
          box-shadow: var(--shadow) !important;
          color: var(--text-primary) !important;
        }
        .sidebar-card { margin-bottom: 1.5rem !important; }
        .summary-card strong { display: block; color: var(--text-primary) !important; margin-bottom: 0.5rem; }
        .value-block { font-size: 2rem; color: var(--accent-strong); font-weight: 700; }
        .metric-card { text-align: center; }
        .metric-card .label { color: var(--text-secondary) !important; margin-bottom: 0.6rem; display: block; font-size: 0.95rem; }
        .metric-card .value { font-size: 1.6rem; color: var(--text-primary) !important; font-weight: 700; }
        .metric-card .subtext { color: var(--text-secondary) !important; margin-top: 0.45rem; font-size: 0.92rem; }
        .result-card { position: relative; transition: transform 0.18s ease; }
        .result-card:hover { transform: translateY(-1px); }
        .result-card.top-result { border-color: var(--accent) !important; box-shadow: 0 24px 48px rgba(79,70,229,0.18) !important; }
        .result-card .title { font-size: 1.05rem; margin-bottom: 0.4rem; color: var(--text-primary) !important; }
        .result-card .badge { display: inline-flex; align-items: center; gap: 0.35rem; padding: 0.38rem 0.75rem; border-radius: 999px; border: 1px solid var(--accent-soft); background: var(--accent-soft); color: var(--accent) !important; font-size: 0.88rem; font-weight: 600; margin-bottom: 0.75rem; }
        .result-card .meta { color: var(--text-secondary) !important; font-size: 0.95rem; margin-bottom: 0.85rem; }
        .result-card .preview { color: var(--text-secondary) !important; line-height: 1.7; }
        /* Improved Button Styling */
        .stButton>button, button {
          border-radius: 12px !important;
          padding: 0.65rem 1rem !important;
          background-color: var(--accent) !important;
          border: 1px solid rgba(255, 255, 255, 0.15) !important;
          box-shadow: 0 8px 24px rgba(79, 70, 229, 0.15) !important;
          
          /* Flexbox alignment and wrapping */
          display: inline-flex !important;
          align-items: center !important;
          justify-content: center !important;
          text-align: center !important;
          white-space: normal !important;
          word-break: break-word !important;
          overflow-wrap: break-word !important;
          
          /* Full width and uniform/flexible height */
          width: 100% !important;
          height: auto !important;
          min-height: 3.8rem !important;
          
          /* Smooth animations */
          transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1) !important;
        }
        
        /* Button Hover & Active States */
        .stButton>button:hover, button:hover {
          background-color: var(--accent-strong) !important;
          border-color: rgba(255, 255, 255, 0.3) !important;
          box-shadow: 0 12px 28px rgba(79, 70, 229, 0.25) !important;
          transform: translateY(-2px) !important;
        }
        .stButton>button:active, button:active {
          transform: translateY(0px) !important;
          box-shadow: 0 4px 12px rgba(79, 70, 229, 0.15) !important;
        }
        
        /* Force high contrast and visibility of button text in all states */
        .stButton>button p, button p,
        .stButton>button span, button span,
        .stButton>button label, button label,
        .stButton>button div, button div {
          color: #ffffff !important;
          font-weight: 600 !important;
          font-size: 0.95rem !important;
          line-height: 1.3 !important;
          text-align: center !important;
          margin: 0 !important;
          padding: 0 !important;
        }
        /* Card-style sections for input areas */
        div[data-testid="stTextInput"], 
        div[data-testid="stSelectbox"] {
          background: var(--card-bg) !important;
          border: 1px solid var(--border) !important;
          border-radius: 16px !important;
          padding: 1.2rem 1.5rem !important;
          box-shadow: var(--shadow) !important;
          margin-bottom: 1.5rem !important;
        }
        div[data-testid="stTextInput"] label, 
        div[data-testid="stSelectbox"] label {
          font-weight: 600 !important;
          color: var(--text-primary) !important;
          font-size: 1.05rem !important;
          margin-bottom: 0.6rem !important;
        }
        /* Style the actual inputs inside the cards */
        input[type="text"], textarea, select, .stTextInput>div>div>input, .stTextArea>div>div>textarea, .stSelectbox>div>div>div>div>select {
          border-radius: 0.95rem !important;
          border: 1px solid var(--border) !important;
          padding: 0.88rem 0.95rem !important;
          background-color: var(--app-bg) !important;
          color: var(--text-primary) !important;
          box-shadow: inset 0 2px 4px rgba(0,0,0,0.02) !important;
        }
        textarea { min-height: 120px !important; }
        .stRadio > div { gap: 0.6rem !important; }
        .stMarkdown>div>p, .stMarkdown>div>li { color: var(--text-secondary) !important; }
        .stAlert { border-radius: 18px !important; }
        .streamlit-expanderHeader { border-radius: 14px !important; }
        .example-chip { display: inline-flex; align-items:center; justify-content:center; margin:0.18rem 0.28rem 0.18rem 0; padding:0.45rem 0.9rem; border-radius:999px; border:1px solid var(--accent-soft); background: transparent; color: var(--accent) !important; cursor:pointer; font-size:0.92rem; transition:background 0.18s ease; }
        .example-chip:hover { background: var(--accent-soft); }
        .divider { height: 1px; background: var(--border); margin: 1.4rem 0; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def example_query_chips(session_key):
    examples = [
        "protect systems from online attacks",
        "find documents by meaning instead of exact words",
        "manage software development tasks",
        "store and retrieve similar data quickly",
    ]
    cols = st.columns(len(examples))
    for idx, example in enumerate(examples):
        if cols[idx].button(example, key=f"{session_key}_example_{idx}"):
            st.session_state[session_key] = example


def render_home_summary():
    df = st.session_state.dataset
    total_documents = len(df) if df is not None and not df.empty else 0
    categories = sorted(df['category'].dropna().unique().tolist()) if df is not None and not df.empty else []
    category_text = ", ".join(categories) if categories else "No categories loaded"
    embedding_dim = "Not built"
    if os.path.exists(os.path.join('artifacts', 'embeddings.npy')):
        try:
            embeddings = np.load(os.path.join('artifacts', 'embeddings.npy'))
            embedding_dim = embeddings.shape[1]
        except Exception:
            embedding_dim = "Unavailable"
    cols = st.columns(4)
    cols[0].markdown("<div class='summary-card'><strong>Total documents</strong><div class='value-block'>{}</div></div>".format(total_documents), unsafe_allow_html=True)
    cols[1].markdown("<div class='summary-card'><strong>Categories</strong><div class='value-block'>{}</div></div>".format(len(categories)), unsafe_allow_html=True)
    cols[2].markdown("<div class='summary-card'><strong>Embedding dimension</strong><div class='value-block'>{}</div></div>".format(embedding_dim), unsafe_allow_html=True)
    cols[3].markdown("<div class='summary-card'><strong>Search methods</strong><div class='value-block'>Semantic + TF-IDF</div></div>", unsafe_allow_html=True)
    with st.expander("Dataset details"):
        if total_documents == 0:
            st.write("No dataset loaded yet. Use the Dataset Manager to upload or load documents.")
        else:
            st.write(f"Loaded dataset with **{total_documents}** documents and **{len(categories)}** categories.")
            st.write(f"Categories: {category_text}")

apply_custom_css()

MENU = [
    "Home / Project Overview",
    "Dataset Manager",
    "Smart Semantic Search",
    "Keyword Search Baseline",
    "Search Comparison",
    "AI Answer Search",
    "Evaluation Dashboard",
    "System Architecture",
    "Ethical & Professional Reflection",
    "About / Final Summary",
]

st.sidebar.title("Navigation")
st.sidebar.markdown("<div class='sidebar-card'><strong>Smart Search Engine</strong><br>Semantic search with FAISS + keyword baseline for final project demonstration.</div>", unsafe_allow_html=True)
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
    render_home_summary()
    st.markdown("<div class='section-card'>", unsafe_allow_html=True)
    st.markdown("""
**Project goal**: Use semantic embeddings to retrieve meaning-based documents and compare this to keyword-only TF-IDF keyword matching.

**Why this matters**: Semantic search can surface relevant content when user queries are phrased differently than the document text, which is essential for strong academic search systems.

**What this app includes**: dataset upload and management, FAISS index building, semantic search, keyword search baseline, side-by-side comparison, and evaluation dashboard.
""")
    st.markdown("</div>", unsafe_allow_html=True)
    st.markdown("### Quick start")
    st.markdown("- Use **Dataset Manager** to upload or load documents and build the FAISS index.")
    st.markdown("- Use **Smart Semantic Search** and **Keyword Search Baseline** to explore results.")
    st.markdown("- Use **Search Comparison** to compare search behavior and **Evaluation Dashboard** to measure accuracy and time.")
    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
    st.markdown("<div class='section-card'><strong>Presentation tip:</strong> Use the sidebar to move quickly between index building, search, comparison, and evaluation.</div>", unsafe_allow_html=True)

elif choice == "Dataset Manager":
    st.header("Dataset Manager")
    st.markdown("<div class='section-card'>", unsafe_allow_html=True)
    st.markdown("Load the dataset from `data/documents.csv` or upload a CSV with columns: id, title, category, content.")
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
        st.warning("No dataset loaded. Copy your dataset into data/documents.csv or upload it here.")
    else:
        categories = sorted(df['category'].dropna().unique().tolist())
        col1, col2 = st.columns([1, 1])
        col1.metric("Total documents", len(df))
        col2.metric("Categories", len(categories))
        st.markdown("**Categories:** " + ", ".join(categories))
        st.dataframe(df)
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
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
            st.info("Building the FAISS index may take a minute depending on dataset size.")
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
    st.markdown("Search for documents by meaning using the vector embedding index.")
    query = st.text_input("Enter search query", key="semantic_query")
    example_query_chips("semantic_query")
    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
    k = st.selectbox("Top k", [3,5,10], index=1)
    cat_filter = st.selectbox("Filter by category (optional)", options=["All"] + (st.session_state.dataset['category'].dropna().unique().tolist() if not st.session_state.dataset.empty else []))
    if st.button("Search", key="semantic_search"):
        if not query:
            st.warning("Enter a query to search.")
        else:
            try:
                index = vector_search.load_faiss_index(os.path.join('artifacts', 'faiss_index.index'))
            except Exception:
                st.error("FAISS index not found. Build the index first in Dataset Manager.")
                st.stop()
            model = embedding_engine.load_embedding_model()
            with st.spinner("Running semantic search..."):
                q_emb = embedding_engine.generate_embeddings(model, [query])
                q_emb = embedding_engine.normalize_embeddings(q_emb)
                results = vector_search.semantic_search(index, q_emb, k=k)
                metadata = pd.read_csv(os.path.join('artifacts', 'metadata.csv'))
            displayed = 0
            top_category = None
            for rank, (idx, score) in enumerate(zip(results['indices'][0], results['scores'][0]), start=1):
                row = metadata.iloc[int(idx)]
                if cat_filter != "All" and row['category'] != cat_filter:
                    continue
                if displayed == 0:
                    top_category = row['category']
                utils.display_result_card(rank, row['title'], row['category'], row['content'], score, 'Semantic', results['time_ms'])
                displayed += 1
            if displayed == 0:
                st.warning("No semantic results matched the selected category filter.")
            else:
                col1, col2, col3 = st.columns(3)
                col1.metric("Results returned", displayed)
                col2.metric("Top category", top_category or "N/A")
                col3.metric("Search time", f"{results['time_ms']:.1f} ms")
                st.success("Semantic search completed successfully.")
                st.markdown("**Interpretation:** Semantic search returns documents that are close in meaning, even when the wording differs from the query.")
            utils.log_search('semantic', query, k, results)

elif choice == "Keyword Search Baseline":
    st.header("Keyword Search Baseline (TF-IDF)")
    st.markdown("Search for documents using keyword overlap and TF-IDF ranking.")
    query = st.text_input("Enter keyword query", key="keyword_query")
    example_query_chips("keyword_query")
    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
    k = st.selectbox("Top k (keyword)", [3,5,10], index=1)
    if st.button("Search Keyword", key="keyword_search"):
        if not query:
            st.warning("Enter a query to search.")
        else:
            df = st.session_state.dataset
            if df is None or df.empty:
                st.error("No dataset loaded.")
            else:
                with st.spinner("Running keyword search..."):
                    tfidf, tfidf_matrix = keyword_search.build_tfidf_index(df)
                    results = keyword_search.keyword_search(tfidf, tfidf_matrix, query, df, k=k)
                if len(results['results']) == 0:
                    st.warning("No keyword search results were returned.")
                else:
                    for r in results['results']:
                        utils.display_result_card(r['rank'], r['title'], r['category'], r['content'], r['score'], 'Keyword', results['time_ms'])
                    top_category = results['results'][0]['category'] if results['results'] else "N/A"
                    col1, col2, col3 = st.columns(3)
                    col1.metric("Results returned", len(results['results']))
                    col2.metric("Top category", top_category)
                    col3.metric("Search time", f"{results['time_ms']:.1f} ms")
                    st.success("Keyword search completed successfully.")
                    st.markdown("**Interpretation:** Keyword search is strongest when query words appear directly in the documents, but it may miss relevant meaning-based results.")
                utils.log_search('keyword', query, k, results)

elif choice == "Search Comparison":
    st.header("Search Comparison")
    st.markdown("Compare semantic search and keyword search side by side for the same query.")
    query = st.text_input("Enter a query to compare searches", key="compare_query")
    example_query_chips("compare_query")
    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
    k = st.selectbox("Top k (comparison)", [3,5,10], index=1)
    if st.button("Compare", key="compare_search"):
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
                with st.spinner("Comparing semantic and keyword search..."):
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
                col1, col2, col3 = st.columns(3)
                col1.metric("Semantic time", f"{sem['time_ms']:.1f} ms")
                col2.metric("Keyword time", f"{key['time_ms']:.1f} ms")
                col3.metric("Compared results", k)
                st.success("Comparison complete.")
                st.markdown("**Interpretation:** Semantic search finds documents by meaning and is useful when queries use different wording. Keyword search favors exact word overlap.")

elif choice == "AI Answer Search":
    from src import ai_answer_engine
    
    st.header("AI Answer Search")
    
    # Check if Gemini API is available
    gemini_status = ai_answer_engine.get_gemini_status()
    
    if not gemini_status['available']:
        st.warning(f"⚠️ {gemini_status.get('error', 'Gemini API is not available.')}")
        st.info("To use AI Answer Search, please:")
        st.markdown("1. Install required packages: `pip install -r requirements.txt`")
        st.markdown("2. Get a free Gemini API key from https://ai.google.dev/")
        st.markdown("3. Create a `.env` file in the project root with: `GEMINI_API_KEY=\"your_key\"`")
        st.markdown("4. Restart the Streamlit app")
    else:
        st.markdown("Ask questions and get AI-generated answers. The system will use local documents when relevant, otherwise it will answer from Gemini general knowledge (or web grounding if available).")
        
        query = st.text_input("Enter your question", key="ai_query")
        st.markdown("**Example questions:**")
        ai_examples = [
            "protect systems from online attacks",
            "what is momo?",
            "what is my age?",
            "what is vector embedding?",
            "latest AI search technology",
        ]
        cols = st.columns(len(ai_examples))
        for idx, example in enumerate(ai_examples):
            if cols[idx].button(example, key=f"ai_example_{idx}"):
                st.session_state["ai_query"] = example
        
        st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
        k = st.selectbox("Top k documents to retrieve", [3, 5, 10], index=1, key="ai_k")
        
        if st.button("Generate Answer", key="ai_generate"):
            if not query:
                st.warning("Enter a question to search.")
            else:
                try:
                    index = vector_search.load_faiss_index(os.path.join('artifacts', 'faiss_index.index'))
                except Exception:
                    st.error("FAISS index not found. Build the index first in Dataset Manager.")
                    st.stop()
                
                model = embedding_engine.load_embedding_model()
                with st.spinner("Retrieving relevant documents and generating answer..."):
                    q_emb = embedding_engine.generate_embeddings(model, [query])
                    q_emb = embedding_engine.normalize_embeddings(q_emb)
                    results = vector_search.semantic_search(index, q_emb, k=k)
                    metadata = pd.read_csv(os.path.join('artifacts', 'metadata.csv'))
                    
                    retrieved_docs = []
                    for idx, score in zip(results['indices'][0], results['scores'][0]):
                        row = metadata.iloc[int(idx)]
                        retrieved_docs.append({
                            'title': row['title'],
                            'category': row['category'],
                            'content': row['content'],
                            'score': score
                        })
                    
                    top_score = results['scores'][0][0] if len(results['scores'][0]) > 0 else 0
                    
                    ai_result = ai_answer_engine.generate_ai_answer(query, retrieved_docs, top_score)
                
                if not ai_result['success']:
                    st.error(ai_result.get('error', 'Failed to generate answer'))
                else:
                    # Determine source label
                    source = ai_result.get('source', 'unknown')
                    if source == 'local+gemini':
                        source_label = 'Answer source: Local indexed documents + Gemini'
                    elif source == 'gemini_general':
                        source_label = 'Answer source: Gemini general knowledge'
                    elif source == 'gemini_web':
                        source_label = 'Answer source: Gemini with web grounding'
                    else:
                        source_label = 'Answer source: Gemini'

                    st.markdown(f"**{source_label}**")
                    if ai_result.get('is_low_relevance'):
                        st.info("No strong match was found in the local dataset; the answer was generated using Gemini general knowledge.")

                    st.markdown("### AI Answer")
                    st.markdown("<div class='section-card'>", unsafe_allow_html=True)
                    st.markdown(ai_result['answer'])
                    st.markdown("</div>", unsafe_allow_html=True)

                    st.markdown("### Retrieved Source Documents")
                    for idx, doc in enumerate(retrieved_docs, 1):
                        used_text = 'Used as context' if not ai_result.get('is_low_relevance') else 'Retrieved (not used as primary context)'
                        st.markdown(
                            f"<div class='result-card'>"
                            f"<div class='title'>{idx}. {doc['title']}</div>"
                            f"<span class='badge'>{doc['category']}</span>"
                            f"<div class='meta'><strong>Semantic score:</strong> {doc['score']:.4f} &middot; <strong>{used_text}</strong></div>"
                            f"<div class='preview'>{doc['content'][:340]}{'...' if len(doc['content']) > 340 else ''}</div>"
                            f"</div>",
                            unsafe_allow_html=True,
                        )

                    col1, col2, col3 = st.columns(3)
                    col1.metric("Documents retrieved", len(retrieved_docs))
                    col2.metric("Top relevance score", f"{top_score:.4f}")
                    col3.metric("Relevance threshold", "0.35")

elif choice == "Evaluation Dashboard":
    st.header("Evaluation Dashboard")
    st.markdown("This dashboard evaluates the semantic and keyword search engines with predefined test queries and compares accuracy and performance.")
    if st.button("Run Full Evaluation", key="run_evaluation"):
        st.info("Evaluation may take a minute. Please wait while test queries are processed.")
        try:
            with st.spinner("Running evaluation across test queries..."):
                results_summary = evaluation.run_full_evaluation()
            st.success("Evaluation completed. Results saved to results/evaluation_results.csv")
            sem_top1 = results_summary['semantic_top1_acc']
            key_top1 = results_summary['keyword_top1_acc']
            sem_top3 = results_summary['semantic_top3_acc']
            key_top3 = results_summary['keyword_top3_acc']
            sem_time = results_summary['semantic_avg_time_ms']
            key_time = results_summary['keyword_avg_time_ms']

            st.markdown("### Summary metrics")
            col1, col2, col3 = st.columns(3)
            col1.metric("Semantic Top-1", f"{sem_top1:.2%}")
            col2.metric("Keyword Top-1", f"{key_top1:.2%}")
            col3.metric("Semantic Top-3", f"{sem_top3:.2%}")
            col4, col5, col6 = st.columns(3)
            col4.metric("Keyword Top-3", f"{key_top3:.2%}")
            col5.metric("Semantic avg time", f"{sem_time:.0f} ms")
            col6.metric("Keyword avg time", f"{key_time:.0f} ms")

            accuracy_df = pd.DataFrame({
                'Top-1 Accuracy': [sem_top1, key_top1],
                'Top-3 Accuracy': [sem_top3, key_top3]
            }, index=['Semantic', 'Keyword'])
            st.markdown("### Accuracy Comparison")
            st.bar_chart(accuracy_df)

            time_df = pd.DataFrame({
                'Average Search Time (ms)': [sem_time, key_time] }, index=['Semantic', 'Keyword'])
            st.markdown("### Search Time Comparison")
            st.bar_chart(time_df)

            st.markdown("**Interpretation:** Semantic search achieved higher Top-1 and Top-3 accuracy in this evaluation, showing it is stronger at retrieving meaning-based results when query wording differs from document text.")
            st.markdown("---")
            dfres = pd.read_csv(os.path.join('results', 'evaluation_results.csv'))
            st.markdown("### Evaluation Results Table")
            st.dataframe(dfres)
        except Exception as e:
            st.error(str(e))

    st.markdown("---")
    st.markdown(
        "<div class='section-card'><strong>How to use this page:</strong> build the FAISS index in Dataset Manager, then press Run Full Evaluation to compare both search methods.</div>",
        unsafe_allow_html=True,
    )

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
