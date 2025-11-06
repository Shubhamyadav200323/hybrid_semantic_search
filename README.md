# Hybrid Semantic Search (Demo)
This is a runnable demo of a hybrid semantic + lexical search system you can open in VS Code.

## How to run
1. Create and activate a Python 3.9+ virtual environment.
   ```bash
   python -m venv venv
   source venv/bin/activate      # Linux/macOS
   venv\Scripts\activate       # Windows
   pip install -r requirements.txt
   ```
2. Run the Flask app:
   ```bash
   python app.py
   ```
3. Open `http://127.0.0.1:5000` in your browser.

## Notes
- This demo **does not** require ElasticSearch. It uses `rank_bm25` for BM25-like lexical retrieval
  and `sentence-transformers` for multilingual embeddings.
- The first run will download a small pretrained model for embeddings (~50-200MB).
- The `/data/sample_docs.csv` contains a few multilingual sample documents.
