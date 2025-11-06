from flask import Flask, request, render_template, jsonify
from search_pipeline import HybridSearch
import os

app = Flask(__name__)
model_dir = os.path.join(os.path.dirname(__file__), 'models')

# Initialize search (this may download model on first run)
search = HybridSearch(data_path='data/sample_docs.csv', model_name='sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')

@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')

@app.route('/search', methods=['POST'])
def search_route():
    q = request.form.get('q','').strip()
    if not q:
        return jsonify({'error':'Empty query'}), 400
    results = search.query(q, top_k=10, alpha=0.6)
    return jsonify({'query': q, 'results': results})

if __name__ == '__main__':
    # For development only. Use gunicorn for production.
    app.run(debug=True, host='0.0.0.0', port=5000)
