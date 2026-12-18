"""Core RAG pipeline: PDF -> text -> chunks -> Gemini embeddings -> ChromaDB -> Gemini answer."""

from __future__ import annotations

import hashlib
import io
import os
from dataclasses import dataclass
from typing import Iterator

import chromadb
from google import genai
from google.genai import types
from pypdf import PdfReader

EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-001")
CHAT_MODEL = os.getenv("CHAT_MODEL", "gemini-3.5-flash-lite")
EMBED_DIM = 768  # smaller vectors = faster search, minimal quality loss
EMBED_BATCH = 100  # Gemini embed_content batch limit
CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_db")
COLLECTION = "documents"

SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions using ONLY the provided "
    "document excerpts. Cite sources inline like [1], [2] using the excerpt numbers. "
    "If the excerpts do not contain the answer, say you couldn't find it in the "
    "uploaded documents instead of guessing."
)


@dataclass
class Chunk:
    text: str
    page: int
    index: int


@dataclass
class Hit:
    text: str
    source: str
    page: int
    distance: float


# --------------------------------------------------------------------------- #
# 1. Extract
# --------------------------------------------------------------------------- #
def extract_pages(pdf_bytes: bytes) -> list[tuple[int, str]]:
    """Return [(page_number, text), ...] for pages that contain text."""
    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append((i, text))
    return pages


# --------------------------------------------------------------------------- #
# 2. Chunk
# --------------------------------------------------------------------------- #
def split_text(text: str, size: int = 1000, overlap: int = 200) -> list[str]:
    """Split text into ~size-char chunks with overlap, preferring natural boundaries."""
    text = " ".join(text.split())
    if len(text) <= size:
        return [text]

    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            # back up to the nearest sentence/space boundary in the last 30% of the window
            window_start = start + int(size * 0.7)
            cut = max(text.rfind(". ", window_start, end), text.rfind("? ", window_start, end),
                      text.rfind("! ", window_start, end))
            if cut == -1:
                cut = text.rfind(" ", window_start, end)
            if cut != -1:
                end = cut + 1
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def chunk_pages(pages: list[tuple[int, str]], size: int = 1000, overlap: int = 200) -> list[Chunk]:
    chunks: list[Chunk] = []
    for page_no, text in pages:
        for piece in split_text(text, size, overlap):
            chunks.append(Chunk(text=piece, page=page_no, index=len(chunks)))
    return chunks


# --------------------------------------------------------------------------- #
# RAG engine
# --------------------------------------------------------------------------- #
class RAG:
    def __init__(self, api_key: str, chroma_path: str = CHROMA_PATH):
        self.client = genai.Client(api_key=api_key)
        self.db = chromadb.PersistentClient(path=chroma_path)
        self.collection = self.db.get_or_create_collection(
            COLLECTION, metadata={"hnsw:space": "cosine"}
        )

    # -- 3. Embed ---------------------------------------------------------- #
    def embed(self, texts: list[str], task_type: str) -> list[list[float]]:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), EMBED_BATCH):
            batch = texts[i : i + EMBED_BATCH]
            resp = self.client.models.embed_content(
                model=EMBED_MODEL,
                contents=batch,
                config=types.EmbedContentConfig(
                    task_type=task_type, output_dimensionality=EMBED_DIM
                ),
            )
            vectors.extend(e.values for e in resp.embeddings)
        return vectors

    # -- 4. Store ---------------------------------------------------------- #
    def add_pdf(self, filename: str, pdf_bytes: bytes) -> tuple[str, int]:
        """Index a PDF. Returns (status, chunk_count). status: 'added' | 'exists' | 'empty'."""
        doc_id = hashlib.sha256(pdf_bytes).hexdigest()[:16]
        if self.collection.get(where={"doc_id": doc_id}, limit=1)["ids"]:
            return "exists", 0

        pages = extract_pages(pdf_bytes)
        chunks = chunk_pages(pages)
        if not chunks:
            return "empty", 0  # likely a scanned PDF with no text layer

        vectors = self.embed([c.text for c in chunks], "RETRIEVAL_DOCUMENT")
        self.collection.add(
            ids=[f"{doc_id}-{c.index}" for c in chunks],
            embeddings=vectors,
            documents=[c.text for c in chunks],
            metadatas=[
                {"doc_id": doc_id, "source": filename, "page": c.page} for c in chunks
            ],
        )
        return "added", len(chunks)

    def list_documents(self) -> dict[str, str]:
        """{doc_id: filename}"""
        metas = self.collection.get(include=["metadatas"])["metadatas"] or []
        return {m["doc_id"]: m["source"] for m in metas}

    def delete_document(self, doc_id: str) -> None:
        self.collection.delete(where={"doc_id": doc_id})

    def reset(self) -> None:
        self.db.delete_collection(COLLECTION)
        self.collection = self.db.get_or_create_collection(
            COLLECTION, metadata={"hnsw:space": "cosine"}
        )

    # -- 5. Retrieve ------------------------------------------------------- #
    def retrieve(self, question: str, k: int = 5, doc_ids: list[str] | None = None) -> list[Hit]:
        if self.collection.count() == 0:
            return []
        qvec = self.embed([question], "RETRIEVAL_QUERY")[0]
        where = {"doc_id": {"$in": doc_ids}} if doc_ids else None
        res = self.collection.query(
            query_embeddings=[qvec],
            n_results=k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        return [
            Hit(text=d, source=m["source"], page=m["page"], distance=dist)
            for d, m, dist in zip(
                res["documents"][0], res["metadatas"][0], res["distances"][0]
            )
        ]

    # -- 6. Generate ------------------------------------------------------- #
    def answer_stream(
        self, question: str, hits: list[Hit], history: list[dict] | None = None
    ) -> Iterator[str]:
        context = "\n\n".join(
            f"[{i}] (source: {h.source}, page {h.page})\n{h.text}"
            for i, h in enumerate(hits, start=1)
        )
        convo = ""
        for turn in (history or [])[-6:]:  # last 3 exchanges for follow-up context
            who = "User" if turn["role"] == "user" else "Assistant"
            convo += f"{who}: {turn['content']}\n"

        prompt = (
            f"Document excerpts:\n{context}\n\n"
            f"Conversation so far:\n{convo or '(none)'}\n\n"
            f"Question: {question}"
        )
        stream = self.client.models.generate_content_stream(
            model=CHAT_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT, temperature=0.2
            ),
        )
        for part in stream:
            if part.text:
                yield part.text