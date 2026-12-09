import numpy as np
from qubo import pairwise_cosine

POOL = 20


def rag_pool(rng, n=POOL, dim=384, common_w=1.10):
    n_topics = int(rng.integers(6, 11))
    # Topic relevance: a few strongly relevant topics, a long tail of weak ones.
    topic_rel = np.sort(rng.beta(2.0, 2.5, size=n_topics))[::-1]
    # Assign candidates to topics; relevant topics get more copies, which is
    # exactly what happens when a fact is restated across a document set.
    weights = topic_rel + 0.15
    weights = weights / weights.sum()
    topic_of = rng.choice(n_topics, size=n, p=weights)
    common = rng.normal(size=dim)
    common /= np.linalg.norm(common)
    topic_vec = rng.normal(size=(n_topics, dim))
    topic_vec /= np.linalg.norm(topic_vec, axis=1, keepdims=True)
    E = np.zeros((n, dim))
    for i in range(n):
        noise = rng.normal(size=dim)
        noise /= np.linalg.norm(noise)
        v = common_w * common + 0.95 * topic_vec[topic_of[i]] + 0.22 * noise
        E[i] = v / np.linalg.norm(v)
    scores = np.clip(topic_rel[topic_of] + rng.normal(0, 0.05, size=n), 0.0, 1.0)
    tokens = rng.integers(150, 261, size=n)
    return {
        "scores": scores.tolist(),
        "tokens": [int(t) for t in tokens],
        "emb": E.tolist(),
        "topic_of": topic_of.tolist(),
        "topic_rel": topic_rel.tolist(),
        "red": pairwise_cosine(E.tolist()),
    }


