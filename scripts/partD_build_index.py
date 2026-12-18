"""Rebuild the persisted Chroma collection (cosine) for the help-centre corpus.
Run: PYTHONPATH=. python scripts/partD_build_index.py
"""
import numpy as np

from app.retrieval import CHROMA_DIR, EMBED_MODEL, build_index, chroma_client, COLLECTION, embed

col, vecs, corpus = build_index()
assert vecs.shape == (18, 384), vecs.shape
norms = np.linalg.norm(vecs, axis=1)
assert np.all(np.abs(norms - 1) < 1e-6)
col = chroma_client().get_collection(COLLECTION)
print(f"embedding model {EMBED_MODEL}: dim {vecs.shape[1]}; unit length max |norm-1| = {np.abs(norms - 1).max():.2e}")
print(f"collection '{COLLECTION}' in {CHROMA_DIR}/: count = {col.count()}, space = {col.metadata.get('hnsw:space')}")
q = "how long does my refund take"
res = col.query(query_embeddings=embed([q]).tolist(), n_results=3, where={"category": "RF"})
print(f"metadata-filtered query (category == 'RF'): {q!r}")
for i, d in zip(res["ids"][0], res["distances"][0]):
    print(f"  {i}  similarity = {1 - d:.4f}")
