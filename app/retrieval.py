"""Help-centre retrieval: dense (Chroma, cosine), BM25, hybrid RRF and cross-encoder re-ranking.

Every retriever indexes the string "<doc_id>: <text>" so policy identifiers are searchable.
"""
import json
import os
import re
from functools import lru_cache

import numpy as np

CORPUS_PATH = "data/help_center.json"
CHROMA_DIR = "chroma_store"
COLLECTION = "help_center"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RRF_K = 60
TOKEN_RE = re.compile(r"[a-z0-9]+")


def load_corpus():
    docs = json.load(open(CORPUS_PATH))
    return [{"doc_id": d["doc_id"], "text": d["text"], "indexed": f"{d['doc_id']}: {d['text']}",
             "category": d["doc_id"].split("-")[1]} for d in docs]


def tokenize(text):
    return TOKEN_RE.findall(text.lower())


@lru_cache(maxsize=1)
def embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED_MODEL, device="cpu")


def embed(texts):
    return np.asarray(embedder().encode(list(texts), normalize_embeddings=True), dtype=np.float64)


def chroma_client():
    import chromadb
    from chromadb.config import Settings
    return chromadb.PersistentClient(path=CHROMA_DIR, settings=Settings(anonymized_telemetry=False))


def build_index():
    """(Re)build the persisted cosine collection. Returns (collection, vectors, corpus)."""
    corpus = load_corpus()
    vecs = embed([d["indexed"] for d in corpus])
    client = chroma_client()
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    col = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
    col.add(ids=[d["doc_id"] for d in corpus], documents=[d["indexed"] for d in corpus],
            embeddings=vecs.tolist(), metadatas=[{"category": d["category"]} for d in corpus])
    return col, vecs, corpus


@lru_cache(maxsize=1)
def collection():
    if not os.path.isdir(CHROMA_DIR):
        raise FileNotFoundError("Chroma store missing: run PYTHONPATH=. python scripts/partD_build_index.py")
    return chroma_client().get_collection(COLLECTION)


def dense_search(query, k=10, where=None):
    """[(doc_id, cosine similarity)], similarity = 1 - cosine distance."""
    res = collection().query(query_embeddings=embed([query]).tolist(), n_results=k, where=where)
    return [(i, 1.0 - d) for i, d in zip(res["ids"][0], res["distances"][0])]


class BM25:
    """Okapi BM25 (k1=1.5, b=0.75) with the letter-and-digit tokenizer; returns positive scores only."""

    def __init__(self, corpus, k1=1.5, b=0.75):
        self.ids = [d["doc_id"] for d in corpus]
        self.docs = [tokenize(d["indexed"]) for d in corpus]
        self.k1, self.b = k1, b
        self.avgdl = np.mean([len(d) for d in self.docs])
        n = len(self.docs)
        df = {}
        for d in self.docs:
            for t in set(d):
                df[t] = df.get(t, 0) + 1
        # BM25+ style non-negative idf: log(1 + (N - df + 0.5) / (df + 0.5))
        self.idf = {t: np.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def scores(self, query):
        q = tokenize(query)
        out = []
        for d in self.docs:
            s, L = 0.0, len(d)
            for t in q:
                f = d.count(t)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * L / self.avgdl))
            out.append(s)
        return np.array(out)

    def search(self, query, k=10):
        s = self.scores(query)
        order = sorted(range(len(s)), key=lambda i: (-s[i], i))
        return [(self.ids[i], float(s[i])) for i in order[:k] if s[i] > 0]


@lru_cache(maxsize=1)
def bm25():
    return BM25(load_corpus())


def hybrid_search(query, k=10):
    """Reciprocal rank fusion of dense top-10 and BM25 top-10: 1/(60 + rank_dense) + 1/(60 + rank_bm25)."""
    dense = [i for i, _ in dense_search(query, 10)]
    sparse = [i for i, _ in bm25().search(query, 10)]
    score = {}
    for lst in (dense, sparse):
        for r, i in enumerate(lst, start=1):
            score[i] = score.get(i, 0.0) + 1.0 / (RRF_K + r)
    return sorted(score.items(), key=lambda t: (-t[1], t[0]))[:k]


@lru_cache(maxsize=1)
def cross_encoder():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(RERANK_MODEL, device="cpu")


def rerank_search(query, k=10):
    cand = [i for i, _ in hybrid_search(query, 10)]
    text = {d["doc_id"]: d["indexed"] for d in load_corpus()}
    s = cross_encoder().predict([(query, text[i]) for i in cand])
    return sorted(zip(cand, map(float, s)), key=lambda t: -t[1])[:k]


RETRIEVERS = {"dense": dense_search, "bm25": lambda q, k=10: bm25().search(q, k),
              "hybrid": hybrid_search, "rerank": rerank_search}
