"""Lightweight RAG over the travel policy doc.

Deliberately dependency-free: pure-Python TF-IDF + cosine similarity over a
handful of markdown chunks. At this corpus size (a few KB of policy text) a
vector DB or hosted embedding API would be pure overhead -- see the
build-vs-buy notes in the README. The interface (`retrieve(query, k)`) is
what matters; swapping in real embeddings later only touches this file.

This module is the first of two anti-hallucination defenses: the LLM step
only ever sees chunks this function actually returned, tagged with their
chunk_id, and the orchestrator later verifies any citation the LLM produces
is a subset of what was retrieved here (see orchestrator/agent.py).
"""
from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path
from typing import Iterable

from app.models import RetrievedChunk

_DOC_PATH = Path(__file__).parent / "docs" / "travel_policy.md"
_CHUNK_HEADER_RE = re.compile(r"^##\s+(?P<id>[A-Z]{2}-\d+):\s+(?P<title>.+)$", re.MULTILINE)
_WORD_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def _load_chunks(doc_path: Path = _DOC_PATH) -> list[dict]:
    text = doc_path.read_text(encoding="utf-8")
    matches = list(_CHUNK_HEADER_RE.finditer(text))
    chunks = []
    for i, m in enumerate(matches):
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        chunks.append({"chunk_id": m.group("id"), "title": m.group("title"), "text": body})
    return chunks


class PolicyRetriever:
    """TF-IDF retriever built once over the (small, static) policy doc."""

    def __init__(self, doc_path: Path = _DOC_PATH):
        self._chunks = _load_chunks(doc_path)
        self._doc_freq: Counter[str] = Counter()
        self._chunk_tf: list[Counter[str]] = []
        for chunk in self._chunks:
            tokens = _tokenize(chunk["text"] + " " + chunk["title"])
            tf = Counter(tokens)
            self._chunk_tf.append(tf)
            self._doc_freq.update(set(tokens))
        self._n_docs = len(self._chunks)

    def _idf(self, term: str) -> float:
        df = self._doc_freq.get(term, 0)
        # +1 smoothing so unseen query terms don't zero out the whole vector.
        return math.log((self._n_docs + 1) / (df + 1)) + 1.0

    def _vectorize(self, tf: Counter[str]) -> dict[str, float]:
        return {term: count * self._idf(term) for term, count in tf.items()}

    @staticmethod
    def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
        common = set(a) & set(b)
        if not common:
            return 0.0
        dot = sum(a[t] * b[t] for t in common)
        norm_a = math.sqrt(sum(v * v for v in a.values()))
        norm_b = math.sqrt(sum(v * v for v in b.values()))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)

    def retrieve(self, query: str, k: int = 3) -> list[RetrievedChunk]:
        query_vec = self._vectorize(Counter(_tokenize(query)))
        scored = []
        for chunk, tf in zip(self._chunks, self._chunk_tf):
            score = self._cosine(query_vec, self._vectorize(tf))
            scored.append((score, chunk))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        top = [pair for pair in scored if pair[0] > 0][:k]
        if not top:
            # Degenerate queries (e.g. no shared vocabulary) still get the
            # single most general chunk rather than nothing, so the agent
            # always has *some* grounded policy context to reason from.
            top = scored[:1]
        return [
            RetrievedChunk(chunk_id=chunk["chunk_id"], title=chunk["title"], text=chunk["text"], score=round(score, 4))
            for score, chunk in top
        ]

    def all_chunk_ids(self) -> set[str]:
        return {c["chunk_id"] for c in self._chunks}


def build_retrieval_query(
    *, disruption_reason: str, segment_types: Iterable[str], tier: str, situation_hints: Iterable[str] = ()
) -> str:
    """Builds the retrieval query from structured context rather than a raw
    user question -- there's no free-text user input in this flow, so the
    query is deterministic and reproducible for evals.

    `situation_hints` lets the caller condition retrieval on what the
    deterministic pre-filter already found (e.g. "a fare exception might
    apply" once evaluate_flight_candidates has produced exception-eligible
    candidates). That's a legitimate signal, not overfitting the query to
    match doc vocabulary -- the orchestrator genuinely knows more about the
    situation at this point than the raw disruption event alone conveys.
    """
    parts = [disruption_reason, tier, "policy"]
    parts.extend(segment_types)
    parts.extend(situation_hints)
    return " ".join(parts)
