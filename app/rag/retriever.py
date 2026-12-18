"""Hybrid retrieval: dense (Chroma) + sparse (BM25) fused with Reciprocal Rank Fusion."""
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional
from rank_bm25 import BM25Okapi
from app.config import MAX_DENSE_DISTANCE
from app.rag.store import get_client


def _tok(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", s.lower())


@dataclass
class Hit:
    doc_id: str
    title: str
    source: str
    url: str
    text: str
    rrf: float
    dense_dist: Optional[float]


class HybridRetriever:
    def __init__(self, collection: str = "medical_kb"):
        self.col = get_client().get_collection(collection)
        d = self.col.get(include=["documents", "metadatas"])
        self.ids, self.docs, self.metas = d["ids"], d["documents"], d["metadatas"]
        self.bm25 = BM25Okapi([_tok(t) for t in self.docs])

    def search(self, query: str, k: int = 4, fetch: int = 10, rrf_k: int = 60) -> list[Hit]:
        n = len(self.ids)
        dense = self.col.query(query_texts=[query], n_results=min(fetch, n), include=["distances"])
        dense_ids = dense["ids"][0]
        dist = dict(zip(dense_ids, dense["distances"][0]))

        scores = self.bm25.get_scores(_tok(query))
        order = sorted(range(n), key=lambda i: scores[i], reverse=True)[:fetch]
        sparse_ids = [self.ids[i] for i in order if scores[i] > 0]

        fused: dict[str, float] = {}
        for ranking in (dense_ids, sparse_ids):
            for rank, doc_id in enumerate(ranking):
                fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (rrf_k + rank + 1)

        pos = {i: j for j, i in enumerate(self.ids)}
        hits = []
        for doc_id in sorted(fused, key=fused.get, reverse=True)[:k]:
            m, j = self.metas[pos[doc_id]], pos[doc_id]
            hits.append(Hit(doc_id, m["title"], m["source"], m["url"], self.docs[j],
                            fused[doc_id], dist.get(doc_id)))
        return hits


@lru_cache(maxsize=1)
def get_retriever() -> HybridRetriever:
    return HybridRetriever()


def is_relevant(hits: list[Hit]) -> bool:
    """Grounding gate: refuse to answer if nothing is semantically close enough."""
    return any(h.dense_dist is not None and h.dense_dist <= MAX_DENSE_DISTANCE for h in hits)


def format_context(hits: list[Hit]) -> str:
    return "\n\n".join(f"[{i}] {h.title} (source: {h.source})\n{h.text}" for i, h in enumerate(hits, 1))


def attach_citations(answer: str, hits: list[Hit]) -> tuple[str, list[dict]]:
    used = sorted({int(n) for n in re.findall(r"\[(\d+)\]", answer) if 1 <= int(n) <= len(hits)})
    cites = [{"n": n, "title": hits[n - 1].title, "source": hits[n - 1].source,
              "url": hits[n - 1].url, "doc_id": hits[n - 1].doc_id} for n in used]
    if cites:
        answer += "\n\n**Sources**\n" + "\n".join(f"- [{c['n']}] {c['title']} — {c['source']}" for c in cites)
    return answer, cites
