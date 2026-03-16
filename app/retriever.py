import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from data_loader import Document


class HybridRetriever:
    def __init__(
        self,
        persist_dir: Path,
        collection_name: str = "thai_securities",
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)

        self.client = chromadb.PersistentClient(path=str(self.persist_dir))
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        self.embedding_model = SentenceTransformer(embedding_model)
        self.docstore_path = self.persist_dir / "docstore.jsonl"

        self._documents: List[Document] = []
        self._bm25: BM25Okapi | None = None
        self._bm25_corpus: List[List[str]] = []

        self._load_docstore()
        if self._documents:
            self._build_bm25()

    def build_index(self, documents: List[Document]) -> None:
        existing = self.collection.get(include=[])
        existing_ids = existing.get("ids", []) if existing else []
        if existing_ids:
            self.collection.delete(ids=existing_ids)
        self._documents = []

        if not documents:
            self._save_docstore()
            self._bm25 = None
            self._bm25_corpus = []
            return

        self._documents = documents
        self._add_to_collection(documents)
        self._build_bm25()
        self._save_docstore()

    def add_documents(self, documents: List[Document]) -> None:
        if not documents:
            return
        self._documents.extend(documents)
        self._add_to_collection(documents)
        self._build_bm25()
        self._save_docstore()

    def hybrid_search(self, query: str, top_k: int = 5, alpha: float = 0.6) -> List[Tuple[Dict, float]]:
        if not self._documents:
            return []

        top_k = max(1, top_k)
        alpha = min(max(alpha, 0.0), 1.0)

        vector_scores = self._vector_search(query, top_k=top_k * 3)
        bm25_scores = self._bm25_search(query)

        combined: Dict[str, float] = {}
        for doc_id, score in vector_scores.items():
            combined[doc_id] = combined.get(doc_id, 0.0) + alpha * score
        for doc_id, score in bm25_scores.items():
            combined[doc_id] = combined.get(doc_id, 0.0) + (1 - alpha) * score

        ranked = sorted(combined.items(), key=lambda item: item[1], reverse=True)[:top_k]
        doc_map = {doc.doc_id: doc for doc in self._documents}

        results: List[Tuple[Dict, float]] = []
        for doc_id, score in ranked:
            doc = doc_map.get(doc_id)
            if not doc:
                continue
            payload = {
                "content": doc.content,
                **doc.metadata,
            }
            results.append((payload, float(score)))

        return results

    def document_count(self) -> int:
        return len(self._documents)

    def _vector_search(self, query: str, top_k: int) -> Dict[str, float]:
        if not self._documents:
            return {}

        query_embedding = self.embedding_model.encode([query], normalize_embeddings=True).tolist()
        n_results = min(top_k, len(self._documents))

        response = self.collection.query(
            query_embeddings=query_embedding,
            n_results=n_results,
            include=["distances", "documents", "metadatas"],
        )

        ids = response.get("ids", [[]])[0]
        distances = response.get("distances", [[]])[0]

        scores: Dict[str, float] = {}
        if not ids:
            return scores

        similarities = [1.0 - float(d) for d in distances]
        normalized = _min_max_normalize(similarities)
        for doc_id, score in zip(ids, normalized):
            scores[str(doc_id)] = float(score)

        return scores

    def _bm25_search(self, query: str) -> Dict[str, float]:
        if not self._bm25 or not self._bm25_corpus:
            return {}

        tokens = _tokenize(query)
        if not tokens:
            return {}

        scores = self._bm25.get_scores(tokens)
        normalized = _min_max_normalize(scores)
        return {doc.doc_id: float(score) for doc, score in zip(self._documents, normalized)}

    def _build_bm25(self) -> None:
        self._bm25_corpus = [_tokenize(doc.content) for doc in self._documents]
        self._bm25 = BM25Okapi(self._bm25_corpus)

    def _add_to_collection(self, documents: List[Document]) -> None:
        embeddings = self.embedding_model.encode(
            [doc.content for doc in documents],
            normalize_embeddings=True,
        ).tolist()

        self.collection.add(
            ids=[doc.doc_id for doc in documents],
            embeddings=embeddings,
            documents=[doc.content for doc in documents],
            metadatas=[doc.metadata for doc in documents],
        )

    def _load_docstore(self) -> None:
        if not self.docstore_path.exists():
            return
        documents: List[Document] = []
        with self.docstore_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                payload = json.loads(line)
                documents.append(
                    Document(
                        doc_id=payload["doc_id"],
                        content=payload["content"],
                        metadata=payload["metadata"],
                    )
                )
        self._documents = documents

    def _save_docstore(self) -> None:
        with self.docstore_path.open("w", encoding="utf-8") as handle:
            for doc in self._documents:
                payload = {
                    "doc_id": doc.doc_id,
                    "content": doc.content,
                    "metadata": doc.metadata,
                }
                handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def _tokenize(text: str) -> List[str]:
    return re.findall(r"\w+", text.lower(), flags=re.UNICODE)


def _min_max_normalize(values: List[float]) -> List[float]:
    if len(values) == 0:
        return []
    min_val = min(values)
    max_val = max(values)
    if max_val == min_val:
        return [1.0 for _ in values]
    return [(val - min_val) / (max_val - min_val) for val in values]
