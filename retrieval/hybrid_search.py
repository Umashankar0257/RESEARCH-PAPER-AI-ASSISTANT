from rank_bm25 import BM25Okapi
import numpy as np

class HybridRetriever:

    def __init__(self, vectordb, documents):

        self.vectordb = vectordb
        self.docs = documents

        corpus = [doc.page_content.split() for doc in documents]
        self.bm25 = BM25Okapi(corpus)

    def search(self, query, k=5):

        # Vector search
        vector_results = self.vectordb.similarity_search(query, k=k)

        # Keyword search
        tokenized_query = query.split()
        bm25_scores = self.bm25.get_scores(tokenized_query)

        top_indices = np.argsort(bm25_scores)[::-1][:k]
        keyword_results = [self.docs[i] for i in top_indices]

        # Combine
        combined = vector_results + keyword_results

        return combined
