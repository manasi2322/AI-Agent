"""Stage 3 - per-contract hybrid search: BM25 + local embeddings, fused by rank.

Modes (CI_RETRIEVAL):
  hybrid  BM25 and embeddings (needs `pip install -e ".[retrieval]"`)
  bm25    keyword only, no model download
A missing embedding package is an error in hybrid mode, not a silent downgrade:
otherwise two evaluation runs could differ in retrieval without anyone noticing.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

import numpy as np
from rank_bm25 import BM25Okapi

from .chunking import Chunk, chunk_document
from .config import Settings
from .errors import ConfigError
from .ingest import Document
from .logging_setup import NULL_EVENT_LOG, EventLog, get_logger

log = get_logger("retrieval")

RRF_K = 60
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # bge-*-en-v1.5 convention
STOPWORDS = frozenset(
    "a an and any are as at be by for from in is it its of on or such that the this to which will with "
    "shall may does do what who when how if".split()
)

Embedder = Callable[[list[str]], np.ndarray]  # returns L2-normalised rows


def tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [t[:-1] if len(t) > 3 and t.endswith("s") and not t.endswith("ss") else t
            for t in tokens if t not in STOPWORDS]


@lru_cache(maxsize=2)
def load_embedder(model_name: str) -> Embedder:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as e:
        raise ConfigError('CI_RETRIEVAL=hybrid needs: pip install -e ".[retrieval]" (or set CI_RETRIEVAL=bm25)') from e
    try:
        model = SentenceTransformer(model_name, device="cpu")
    except Exception as e:  # download or cache failure: many possible types
        raise ConfigError(f"Could not load embedding model {model_name!r} (or set CI_RETRIEVAL=bm25): {e}") from e
    return lambda texts: np.asarray(model.encode(texts, normalize_embeddings=True, show_progress_bar=False))


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


class ContractIndex:
    """Search index for exactly one contract; never shared between contracts."""

    def __init__(self, chunks: list[Chunk], embedder: Embedder | None = None):
        self.chunks = chunks
        self.embedder = embedder
        # The heading is searchable even for clauses that do not repeat its words.
        texts = [c.text if c.heading in c.text else f"{c.heading}\n{c.text}" for c in chunks]
        self._tokens = [tokenize(t) or ["_"] for t in texts]
        self._bm25 = BM25Okapi(self._tokens)
        self._vectors = embedder(texts) if embedder else None

    def _bm25_ranking(self, query: str) -> list[int]:
        q = tokenize(query)
        scores = self._bm25.get_scores(q)
        matching = [i for i, toks in enumerate(self._tokens) if set(q) & set(toks)]
        return sorted(matching, key=lambda i: -scores[i])

    def _vector_ranking(self, query: str) -> list[int]:
        sims = self._vectors @ self.embedder([QUERY_PREFIX + query])[0]
        return list(np.argsort(-sims, kind="stable"))

    def search(self, query: str, k: int = 5) -> list[Hit]:
        rankings = [self._bm25_ranking(query)]
        if self._vectors is not None:
            rankings.append(self._vector_ranking(query))
        fused: dict[int, float] = {}
        for ranking in rankings:
            for rank, i in enumerate(ranking, 1):
                fused[int(i)] = fused.get(int(i), 0.0) + 1.0 / (RRF_K + rank)
        best = sorted(fused.items(), key=lambda item: (-item[1], item[0]))[:k]
        return [Hit(self.chunks[i], round(score, 5)) for i, score in best]


def build_index(doc: Document, settings: Settings, events: EventLog = NULL_EVENT_LOG) -> ContractIndex:
    embedder = load_embedder(settings.embedding_model) if settings.retrieval == "hybrid" else None
    t0 = time.perf_counter()
    index = ContractIndex(chunk_document(doc.text), embedder)
    latency = time.perf_counter() - t0
    events.emit("index_built", doc_id=doc.doc_id, mode=settings.retrieval, chunks=len(index.chunks),
                latency_s=round(latency, 3))
    log.info("Indexed %s: %d chunks, %s, %.2fs", doc.doc_id, len(index.chunks), settings.retrieval, latency)
    return index
