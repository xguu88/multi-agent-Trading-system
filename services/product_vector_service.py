"""Lazy CPU embeddings and persistent Chroma; no inventory or order writes."""
#向量数据库chroma写入函数、embedding函数、搜索函数
from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path

from config import get_settings
from services.product_document_builder import ProductDocumentBuilder


class ProductVectorService:
    def __init__(self, path=None, collection=None, encoder=None):
        settings = get_settings()
        configured = Path(path or settings.rag_index_path)
        self.path = str((configured if configured.is_absolute() else
                         Path(__file__).resolve().parents[1] / configured).resolve())
        self.name = settings.rag_collection
        self.model_name = settings.rag_embedding_model
        self.collection = collection
        self.encoder = encoder
        self.client = None
        self.lock = threading.RLock()

    def _open(self):
        if self.collection is None:
            import chromadb
            self.client = chromadb.PersistentClient(path=self.path)
            self.collection = self.client.get_or_create_collection(
                self.name, embedding_function=None,
                metadata={"hnsw:space": "cosine", "embedding_model": self.model_name},
            )
            if self.collection.metadata.get("embedding_model") != self.model_name:
                raise ValueError("Embedding model changed: rebuild a separate collection")

    def _encode(self, texts, query=False):
        if self.encoder is None:
            from sentence_transformers import SentenceTransformer
            self.encoder = SentenceTransformer(self.model_name, device="cpu", local_files_only=True)
        if query:
            texts = ["为这个句子生成表示以用于检索相关文章：" + text for text in texts]
        return self.encoder.encode(texts, normalize_embeddings=True, show_progress_bar=False).tolist()

    def _upsert(self, products, rebuild=False):
        with self.lock:
            self._open()
            unique = {p.product_id: p for p in products}
            if unique:
                documents, metadata = zip(*(ProductDocumentBuilder.build(p) for p in unique.values()))
                embeddings = self._encode(list(documents))
                self.collection.upsert(ids=list(unique), documents=list(documents),
                                       metadatas=list(metadata), embeddings=embeddings)
            if rebuild:
                obsolete = set(self.collection.get()["ids"]) - set(unique)
                if obsolete:
                    self.collection.delete(ids=list(obsolete))
            return self.collection.count()

    async def upsert_products(self, products):
        return await asyncio.to_thread(self._upsert, list(products))

    async def build_index(self, products):
        return await self.upsert_products(products)

    async def rebuild_index(self, products):
        return await asyncio.to_thread(self._upsert, list(products), True)

    def _search(self, query, top_k):
        with self.lock:
            self._open()
            if not query.strip() or self.collection.count() == 0:
                return {"hits": [], "timings": {}}
            start = time.perf_counter()
            embedding = self._encode([query], query=True)
            encoded = time.perf_counter()
            result = self.collection.query(query_embeddings=embedding,
                n_results=min(top_k, self.collection.count()), include=["metadatas", "distances"])
            end = time.perf_counter()
            return {"hits": [{"product_id": pid, "similarity": max(-1.0, min(1.0, 1 - distance)),
                              "metadata": metadata}
                             for pid, distance, metadata in zip(result["ids"][0], result["distances"][0], result["metadatas"][0])],
                    "timings": {"embedding_ms": (encoded-start)*1000, "vector_ms": (end-encoded)*1000}}

    async def semantic_search(self, query: str, top_k: int = 10):
        if not 1 <= top_k <= 100:
            raise ValueError("top_k must be between 1 and 100")
        return await asyncio.to_thread(self._search, query, top_k)

    async def delete_product(self, product_id):
        def delete():
            with self.lock:
                self._open()
                self.collection.delete(ids=[product_id])
        await asyncio.to_thread(delete)

    async def health_check(self):
        def check():
            with self.lock:
                self._open()
                return {"count": self.collection.count(), "model": self.model_name, "path": self.path}
        return await asyncio.to_thread(check)
