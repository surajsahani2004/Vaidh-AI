"""Pointwise reranking with optional bigram coverage."""
import math
import re
from collections import Counter
from common import clean

def norm(s):
    return " ".join(re.findall(r"\w+", clean(s).casefold()))


def features(question, passage, bigrams):
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    def tokens(t):
        return [x for x in norm(t).split() if x not in ENGLISH_STOP_WORDS]
    q, p = tokens(question), tokens(passage)
    left, right = Counter(q), Counter(p)
    matches = set(q) & set(p)
    cosine = sum(left[t]*right[t] for t in matches) / max(1, math.sqrt(
        sum(n*n for n in left.values()) * sum(n*n for n in right.values())))
    nums = {w for w in left if w.isdigit()}
    values = [len(matches)/max(len(left), 1), cosine, len(nums & matches)/max(1, len(nums))]
    if bigrams:
        q2, p2 = set(zip(q, q[1:])), set(zip(p, p[1:]))
        values.append(len(q2 & p2)/max(1, len(q2)))
    return values


def predict(model, q, p):
    import numpy as np
    logit = np.dot(features(q, p, model["bigrams"]), model["weights"]) + model["bias"]
    return 1 / (1 + math.exp(-logit))


def rerank(lib, q, pool, model):
    scores = {i: predict(model, q, lib.passage(i)) for i in pool}
    return sorted(pool, key=lambda i: -scores[i]), scores


def fit(train, c, bigrams):
    from sklearn.linear_model import LogisticRegression
    x = [features(r["question"], r["passage"], bigrams) for r in train]
    m = LogisticRegression(C=c, random_state=42, max_iter=500).fit(x, [r["label"] for r in train])
    return dict(C=c, bigrams=bigrams, weights=m.coef_[0].tolist(), bias=float(m.intercept_[0]))
