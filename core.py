"""Full-library retrieval. No evaluation labels enter search or answer selection."""
import re
from statistics import mean
from functools import cached_property

import numpy as np
from sparse import BM25Okapi
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from common import digest


def eligible(d, filters):
    for field in ("court", "document_type"):
        if filters.get(field) and d.get(field) != filters[field]:
            return False
    date = d.get("decision_date")
    return all(not filters.get(key) or bool(date and op(date, filters[key]))
               for key, op in (("decision_date_to", str.__le__), ("decision_date_from", str.__ge__)))


class Library:
    def __init__(self, records, fast=True):
        self.docs = {d["document_id"]: d for d in records}
        self.chunks = []
        self.words = 0
        for k, d in self.docs.items():
            words = list(re.finditer(r"\S+", d["text"]))
            if len(words) != d["word_count"] or digest(d["text"].encode()) != d["text_sha256"]:
                raise ValueError(f"Source count or hash mismatch for {k}")
            self.words += len(words)
            for i in range(0, len(words), 130):
                end = min(i + 200, len(words))
                self.chunks.append((k, words[i].start(), words[end - 1].end()))
                if end == len(words):
                    break
        if len(self.docs) < 2 or len(self.docs) != len(records) or {c[0] for c in self.chunks} != self.docs.keys():
            raise ValueError("Incomplete library")
        self.vec = TfidfVectorizer(stop_words="english", sublinear_tf=True, dtype=np.float32)
        texts = [self.passage(i) for i in range(len(self.chunks))]
        x = self.vec.fit_transform(texts)
        self.tokens = self.vec.build_analyzer()
        self.bm = BM25Okapi([self.tokens(t) for t in texts])
        self.svd = TruncatedSVD(min(96, len(texts)-1, x.shape[1]-1), n_iter=4, random_state=42)
        with threadpool_limits(2):
            self.emb = normalize(self.svd.fit_transform(x))
        if self.bm.corpus_size != len(self.chunks) or len(self.emb) != len(self.chunks):
            raise ValueError("Incomplete index")
        self.postings = None
        if fast:
            self.build_postings()

    def build_postings(self):
        # Store exactly the per-term contribution from BM25Okapi for nonzero frequencies.
        from scipy.sparse import csr_matrix
        bm = self.bm
        self.term_id = {term: j for j, term in enumerate(bm.idf)}
        values, columns, pointers = [], [], [0]
        for length, freqs in zip(bm.doc_len, bm.doc_freqs):
            penalty = bm.k1 * (1 - bm.b + bm.b * length / bm.avgdl)
            for term, count in freqs.items():
                columns.append(self.term_id[term])
                values.append(bm.idf[term] * (count * (bm.k1 + 1) / (count + penalty)))
            pointers.append(len(values))
        self.postings = csr_matrix((values, columns, pointers), shape=(len(self.chunks), len(bm.idf))).tocsc()

    def sparse(self, terms):
        if self.postings is None:
            return self.bm.get_scores(terms)
        scores = np.zeros(len(self.chunks))
        mat = self.postings
        for term in terms:
            if term in self.term_id:
                j = self.term_id[term]
                start, end = mat.indptr[j:j+2]
                scores[mat.indices[start:end]] += mat.data[start:end]
        return scores

    def passage(self, i):
        k, a, b = self.chunks[i]
        return self.docs[k]["text"][a:b]

    def location(self, i):
        k, a, b = self.chunks[i]
        return dict(chunk=i, document_id=k, text_sha256=self.docs[k]["text_sha256"],
                    offset_start=a, offset_end=b)

    @cached_property
    def case_index(self):
        # The benchmark uses unrestricted public retrieval and never needs this index.
        from case_lookup import CaseIndex
        return CaseIndex(self.docs)

    def search(self, q, filters=None, *, document_id=None):
        terms = self.tokens(q)
        a = self.sparse(terms)
        b = self.emb @ normalize(self.svd.transform(self.vec.transform([q])))[0]
        ids = {k for k, d in self.docs.items() if eligible(d, filters or {})}

        if document_id is not None:
            ids.intersection_update({document_id})

        def order(scores):
            result = []
            for i in np.argsort(-scores, kind="stable"):
                if scores[i] <= 0 or len(result) == 100:
                    break
                if self.chunks[i][0] in ids:
                    result.append(int(i))
            return result

        sparse, dense = order(a), order(b)
        fused = np.zeros(len(a))
        for ranks in [sparse, dense]:
            for n, i in enumerate(ranks, 1):
                fused[i] += 1 / (60 + n)
        return dict(Sparse=sparse[:20], Dense=dense[:20], Hybrid=order(fused)[:20])


def answer(lib, q, ids, graph_ids=(), *, intent="topic"):
    """Extract exact spans from the supplied candidate order without changing it."""
    from passages import extract
    return extract(lib,q,ids,graph_ids,intent)


def score(locations, gold):
    targets = {(g["document_id"], g["text_sha256"], g["offset_start"], g["offset_end"]) for g in gold}
    hits, rr = set(), 0.0
    for rank, loc in enumerate(locations[:5], 1):
        for k, sha, a, b in targets:
            overlap = min(b, loc["offset_end"]) - max(a, loc["offset_start"])
            if k == loc["document_id"] and sha == loc["text_sha256"] and 2 * overlap >= b - a:
                hits.add((k, sha, a, b))
                rr = rr or 1 / rank
    return dict(recall=len(hits)/len(targets), rr=rr)


def averages(results):
    return {m: {metric: mean(r[metric] for r in results if r["method"] == m)
                for metric in ("recall", "rr")} for m in sorted({r["method"] for r in results})}
