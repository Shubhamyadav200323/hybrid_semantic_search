import pandas as pd
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import minmax_scale
from sklearn.metrics.pairwise import cosine_similarity
import os

class HybridSearch:
    def __init__(self, data_path='data/sample_docs.csv', model_name='sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'):
        self.data_path = data_path
        self.df = pd.read_csv(data_path)
        # prepare corpus for BM25 (simple whitespace tokenization)
        self.corpus_tokens = [str(t).split() for t in self.df['body'].fillna('')]
        self.bm25 = BM25Okapi(self.corpus_tokens)
        # load sentence-transformers model
        print('Loading embedding model (this may take a while on first run)...')
        self.model = SentenceTransformer(model_name)
        # precompute document embeddings
        texts = self.df['body'].fillna('').tolist()
        self.doc_embeddings = self.model.encode(texts, show_progress_bar=True)
        # normalize doc embeddings (optional)
        # self.doc_embeddings = self.doc_embeddings / np.linalg.norm(self.doc_embeddings, axis=1, keepdims=True)

    def query(self, q, top_k=10, alpha=0.6):
        # BM25 retrieval
        q_tokens = str(q).split()
        bm25_scores = self.bm25.get_scores(q_tokens)
        # get top K candidate indices
        topk_idx = np.argsort(bm25_scores)[::-1][:max(top_k, 50)]
        candidates = list(topk_idx)
        # semantic scores
        q_emb = self.model.encode([q])
        doc_embs = self.doc_embeddings[candidates]
        sem_scores = cosine_similarity(q_emb, doc_embs).flatten()
        bm25_subset = np.array(bm25_scores)[candidates].astype(float)
        # normalize
        norm_bm25 = minmax_scale(bm25_subset) if len(bm25_subset)>0 else bm25_subset
        norm_sem = minmax_scale(sem_scores) if len(sem_scores)>0 else sem_scores
        fused = alpha * norm_sem + (1-alpha) * norm_bm25
        # prepare results
        ranked_idx = np.argsort(fused)[::-1][:top_k]
        results = []
        for r in ranked_idx:
            idx = candidates[r]
            results.append({
                'doc_id': str(self.df.loc[idx,'doc_id']),
                'language': str(self.df.loc[idx,'language']),
                'title': str(self.df.loc[idx,'title']),
                'body_snippet': str(self.df.loc[idx,'body'])[:300],
                'bm25_score': float(bm25_subset[r]),
                'sem_score': float(sem_scores[r]),
                'fused_score': float(fused[r])
            })
        return results
