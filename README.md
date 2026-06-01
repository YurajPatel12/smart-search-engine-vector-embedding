# Smart Search Engine Using Vector Embedding

Project demonstrating a semantic search engine using sentence-transformers and FAISS, compared with a TF-IDF keyword baseline. Now includes AI-powered answer generation using Google Gemini API.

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

# macOS/Linux
source venv/bin/activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the app:

```bash
streamlit run app.py
```

AI Answer Search Setup

To use the AI Answer Search feature powered by Google Gemini:

**Step 1: Get a free Gemini API key**
   - Visit https://ai.google.dev/
   - Click "Get API key" or go to Google AI Studio
   - Create and copy a new API key

**Step 2: Create `.env` file**
   - Create a new file called `.env` in the project root directory (same folder as app.py)
   - Add this line (replace with your real key):

```
GEMINI_API_KEY="your_actual_api_key_here"
```

**Step 3: Verify .gitignore**
   - Make sure `.env` is in `.gitignore` (it already is in this project)
   - This prevents your API key from being pushed to GitHub

**Step 4: Run the app**

```bash
python -m streamlit run app.py
```

**Step 5: Navigate to AI Answer Search**
   - Use the sidebar to select "AI Answer Search"
   - Enter a question and click "Generate Answer"

**Troubleshooting:**
- If you see "Gemini API key not found", check that:
  1. `.env` file exists in the project root
  2. `GEMINI_API_KEY="your_key"` is correctly formatted
  3. You've restarted the Streamlit app
- If dependencies are missing, run: `pip install -r requirements.txt`

If `data/documents.csv` is missing, the app will show instructions to copy the file from the path above.

Project structure
- app.py: Streamlit application
- data/: dataset and test queries
- src/: modular source code (including ai_answer_engine.py for Gemini integration)
- artifacts/: saved FAISS index and embeddings
- results/: evaluation outputs and logs
- screenshots/: screenshot guide
- .env: API keys (not in version control)

See the in-app pages for descriptions of methods, evaluation, and architecture.

