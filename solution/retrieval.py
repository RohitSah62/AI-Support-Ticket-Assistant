"""Local hybrid retrieval over past tickets and module notes.

Combines:
1. TF-IDF cosine similarity (unigrams + bigrams)
2. BM25Okapi lexical scoring
3. Exact matching on error codes and config keys

Strictly isolates the knowledge base to `past_tickets.json` and `data/modules/*.txt`.
"""

from __future__ import annotations

import json
import pickle
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_\-\.]*")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall((text or "").lower())


def _normalize_scores(arr: np.ndarray) -> np.ndarray:
    if arr.size == 0:
        return arr
    max_v = float(np.max(arr))
    min_v = float(np.min(arr))
    if max_v <= 0 or max_v == min_v:
        return np.zeros_like(arr, dtype=float)
    return (arr - min_v) / (max_v - min_v)


@dataclass
class KBDocument:
    doc_id: str
    source_type: str  # "ticket" or "module_note"
    module: str
    text: str
    tokens: list[str]
    error_codes: list[str] = field(default_factory=list)
    config_keys: list[str] = field(default_factory=list)
    resolved_by_role: str | None = None
    subject: str = ""
    root_cause: str = ""
    solution: str = ""
    resolution_steps: list[str] = field(default_factory=list)


@dataclass
class RetrievalHit:
    doc: KBDocument
    score: float
    tfidf_score: float
    bm25_score: float
    exact_match_score: float
    snippet: str


class HybridRetriever:
    """Deterministic hybrid retriever backed by TF-IDF, BM25, and exact code/key matching."""

    def __init__(
        self,
        documents: list[KBDocument],
        vectorizer: TfidfVectorizer,
        tfidf_matrix: Any,
        bm25: BM25Okapi,
    ) -> None:
        self.documents = documents
        self.vectorizer = vectorizer
        self.tfidf_matrix = tfidf_matrix
        self.bm25 = bm25
        self.valid_ids: set[str] = {d.doc_id for d in documents}

    @classmethod
    def build(cls, tickets_path: Path, modules_dir: Path) -> "HybridRetriever":
        tickets_raw = json.loads(Path(tickets_path).read_text(encoding="utf-8"))
        if not isinstance(tickets_raw, list):
            raise ValueError(f"Expected a JSON list in {tickets_path}")

        documents: list[KBDocument] = []
        for t in tickets_raw:
            # Guard against accidental evaluation-format data (`{"input": ..., "gold": ...}`)
            if "input" in t and "gold" in t:
                raise ValueError(
                    "Refusing to index evaluation/practice tickets into the knowledge base."
                )
            tid = str(t["ticket_id"])
            error_codes = [str(c).strip() for c in (t.get("error_codes") or []) if c]
            config_keys = [str(k).strip() for k in (t.get("config_keys") or []) if k]
            steps = [str(s).strip() for s in (t.get("resolution_steps") or []) if s]
            parts = [
                f"Ticket {tid}",
                f"Subject: {t.get('subject', '')}",
                f"Description: {t.get('description', '')}",
                f"Attachments: {t.get('attachments_text') or ''}",
                f"Root cause: {t.get('root_cause', '')}",
                f"Solution: {t.get('solution', '')}",
                f"Steps: {' ; '.join(steps)}",
                f"Error codes: {' '.join(error_codes)}",
                f"Config keys: {' '.join(config_keys)}",
            ]
            full_text = "\n".join(parts)
            documents.append(
                KBDocument(
                    doc_id=tid,
                    source_type="ticket",
                    module=str(t.get("module") or "other").lower(),
                    text=full_text,
                    tokens=tokenize(full_text),
                    error_codes=error_codes,
                    config_keys=config_keys,
                    resolved_by_role=t.get("resolved_by_role"),
                    subject=str(t.get("subject") or ""),
                    root_cause=str(t.get("root_cause") or ""),
                    solution=str(t.get("solution") or ""),
                    resolution_steps=steps,
                )
            )

        for mod_file in sorted(Path(modules_dir).glob("*.txt")):
            mod_name = mod_file.stem.lower()
            mod_id = f"MOD-{mod_file.stem.upper()}"
            content = mod_file.read_text(encoding="utf-8")
            documents.append(
                KBDocument(
                    doc_id=mod_id,
                    source_type="module_note",
                    module=mod_name,
                    text=content,
                    tokens=tokenize(content),
                    subject=f"{mod_name} module notes",
                    solution=content,
                )
            )

        if not documents:
            raise ValueError("No documents found to build the retrieval index.")

        corpus = [d.text for d in documents]
        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            stop_words="english",
            token_pattern=r"(?u)\b[a-zA-Z0-9][a-zA-Z0-9_\-\.]*\b",
        )
        tfidf_matrix = vectorizer.fit_transform(corpus)
        bm25 = BM25Okapi([d.tokens for d in documents])
        return cls(documents=documents, vectorizer=vectorizer, tfidf_matrix=tfidf_matrix, bm25=bm25)

    def save(self, index_dir: Path) -> Path:
        index_dir.mkdir(parents=True, exist_ok=True)
        out_path = index_dir / "kb_index.pkl"
        with out_path.open("wb") as f:
            pickle.dump(
                {
                    "documents": self.documents,
                    "vectorizer": self.vectorizer,
                    "tfidf_matrix": self.tfidf_matrix,
                    "bm25": self.bm25,
                },
                f,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        return out_path

    @classmethod
    def load(cls, index_dir: Path) -> "HybridRetriever":
        path = index_dir / "kb_index.pkl"
        if not path.exists():
            raise FileNotFoundError(
                f"Index not found at {path}. Run `python -m solution index --tickets data/tickets/past_tickets.json` first."
            )
        with path.open("rb") as f:
            data = pickle.load(f)
        return cls(
            documents=data["documents"],
            vectorizer=data["vectorizer"],
            tfidf_matrix=data["tfidf_matrix"],
            bm25=data["bm25"],
        )

    def search(self, query_text: str, top_k_tickets: int = 5, top_k_modules: int = 2) -> list[RetrievalHit]:
        query_clean = (query_text or "").strip()
        if not query_clean:
            return []

        query_tokens = tokenize(query_clean)
        query_lower = query_clean.lower()

        q_vec = self.vectorizer.transform([query_clean])
        tfidf_raw = cosine_similarity(q_vec, self.tfidf_matrix).flatten()
        bm25_raw = np.array(self.bm25.get_scores(query_tokens), dtype=float)

        tfidf_norm = _normalize_scores(tfidf_raw)
        bm25_norm = _normalize_scores(bm25_raw)

        exact_scores = np.zeros(len(self.documents), dtype=float)
        for i, doc in enumerate(self.documents):
            hits = 0
            for code in doc.error_codes:
                if code.lower() in query_lower:
                    hits += 2
            for key in doc.config_keys:
                if key.lower() in query_lower:
                    hits += 1
            if hits > 0:
                exact_scores[i] = min(1.0, hits / 2.0)

        combined = 0.45 * tfidf_norm + 0.35 * bm25_norm + 0.20 * exact_scores

        ticket_hits: list[RetrievalHit] = []
        module_hits: list[RetrievalHit] = []

        for i, doc in enumerate(self.documents):
            score = float(combined[i])
            if score <= 0.0 and float(tfidf_raw[i]) <= 0.0 and float(bm25_raw[i]) <= 0.0:
                continue
            snippet = (doc.solution or doc.text)[:300].strip().replace("\n", " ")
            hit = RetrievalHit(
                doc=doc,
                score=round(score, 4),
                tfidf_score=round(float(tfidf_raw[i]), 4),
                bm25_score=round(float(bm25_norm[i]), 4),
                exact_match_score=round(float(exact_scores[i]), 4),
                snippet=snippet,
            )
            if doc.source_type == "ticket":
                ticket_hits.append(hit)
            else:
                module_hits.append(hit)

        ticket_hits.sort(key=lambda h: h.score, reverse=True)
        module_hits.sort(key=lambda h: h.score, reverse=True)

        results = ticket_hits[:top_k_tickets] + module_hits[:top_k_modules]
        results.sort(key=lambda h: h.score, reverse=True)
        return results
