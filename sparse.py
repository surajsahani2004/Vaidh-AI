"""Small Okapi BM25 reference scorer for the public demo."""
from collections import Counter
from math import log
import numpy as np


class BM25Okapi:
    def __init__(self, documents, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.doc_freqs = [Counter(doc) for doc in documents]
        self.doc_len = [len(doc) for doc in documents]
        self.corpus_size = len(documents)
        self.avgdl = sum(self.doc_len) / self.corpus_size
        df = Counter(term for counts in self.doc_freqs for term in counts)
        self.idf = {term: log(1 + (self.corpus_size - n + .5) / (n + .5))
                    for term, n in df.items()}

    def get_scores(self, terms):
        result = np.zeros(self.corpus_size)
        for i, counts in enumerate(self.doc_freqs):
            length = self.doc_len[i] / self.avgdl
            norm = self.k1 * (1 - self.b + self.b * length)
            for term in terms:
                tf = counts[term]
                result[i] += self.idf.get(term, 0) * tf * (self.k1 + 1) / (tf + norm)
        return result
