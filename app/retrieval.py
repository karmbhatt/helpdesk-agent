"""Retrieval by meaning (embeddings), by exact words (BM25), or both merged with RRF."""

import hashlib
import re
from pathlib import Path
from typing import Literal, TypedDict

import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi

RRF_K = 60  # standard constant from the Reciprocal Rank Fusion paper
STOPWORDS = set(
    "a an and are as at be by can do does for from how i if in is it my of on or our the to "
    "we what when where which who will with you your".split()
)


class Chunk(TypedDict):
    id: str  # "vpn.md#Setup"
    source: str
    text: str


def load_chunks(kb_dir: Path) -> list[Chunk]:
    """Split each Markdown file at its headings, so a chunk is one complete topic."""
    by_heading = MarkdownHeaderTextSplitter([("#", "title"), ("##", "section")])
    by_size = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=150)
    chunks: list[Chunk] = []
    for path in sorted(kb_dir.glob("*.md")):
        for doc in by_heading.split_text(path.read_text(encoding="utf-8")):
            title = doc.metadata.get("title", path.stem)
            section = doc.metadata.get("section", "Overview")
            for i, part in enumerate(by_size.split_text(doc.page_content)):
                suffix = f"~{i}" if i else ""
                chunks.append(
                    Chunk(
                        id=f"{path.name}#{section}{suffix}",
                        source=path.name,
                        # Keep the heading in the text: it carries a lot of meaning.
                        text=f"{title} > {section}\n{part}",
                    )
                )
    if not chunks:
        raise ValueError(f"No Markdown documents found in {kb_dir}")
    return chunks


def tokenize(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


def reciprocal_rank_fusion(rankings: list[list[str]]) -> list[str]:
    """Merge ranked lists by position. Scores from BM25 and cosine are not comparable; ranks are."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1 / (RRF_K + rank)
    return sorted(scores, key=scores.__getitem__, reverse=True)


class Retriever:
    def __init__(self, chunks: list[Chunk], client=None, embedding_function=None):
        self.chunks = {c["id"]: c for c in chunks}
        self._ids = list(self.chunks)
        self._bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])

        # Naming the collection after its content re-embeds only when documents change.
        digest = hashlib.sha256("".join(c["id"] + c["text"] for c in chunks).encode()).hexdigest()
        self._vectors = (client or chromadb.EphemeralClient()).get_or_create_collection(
            f"kb-{digest[:16]}",
            embedding_function=embedding_function or DefaultEmbeddingFunction(),
            configuration={"hnsw": {"space": "cosine"}},
        )
        if self._vectors.count() != len(chunks):
            self._vectors.upsert(ids=self._ids, documents=[c["text"] for c in chunks])

    def _keyword(self, query: str, n: int) -> list[str]:
        scores = self._bm25.get_scores(tokenize(query))
        ranked = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
        return [self._ids[i] for i in ranked[:n] if scores[i] > 0]

    def _vector(self, query: str, n: int) -> list[str]:
        n = min(n, len(self._ids))
        return self._vectors.query(query_texts=[query], n_results=n)["ids"][0]

    def search(
        self, query: str, k: int = 4, mode: Literal["vector", "keyword", "hybrid"] = "vector"
    ) -> list[Chunk]:
        pool = k * 3
        if mode == "keyword":
            ids = self._keyword(query, pool)
        elif mode == "vector":
            ids = self._vector(query, pool)
        else:
            ids = reciprocal_rank_fusion([self._keyword(query, pool), self._vector(query, pool)])
        return [self.chunks[i] for i in ids[:k]]
