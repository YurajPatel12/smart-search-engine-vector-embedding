# Smart Search Engine Using Vector Embedding

Project demonstrating a semantic search engine using sentence-transformers and FAISS, compared with a TF-IDF keyword baseline.

Dataset
- Expected dataset path on your machine:

  C:\\Users\\David\\Desktop\\E170\\documents.csv

- Please copy that file to:

  data/documents.csv

Installation
1. Create virtual env:

```bash
python -m venv venv

# Windows
venv\Scripts\activate

pip install -r requirements.txt
```

2. Run the app:

```bash
streamlit run app.py
```

If `data/documents.csv` is missing, the app will show instructions to copy the file from the path above.

Project structure
- app.py: Streamlit application
- data/: dataset and test queries
- src/: modular source code
- artifacts/: saved FAISS index and embeddings
- results/: evaluation outputs and logs
- screenshots/: screenshot guide

See the in-app pages for descriptions of methods, evaluation, and architecture.
