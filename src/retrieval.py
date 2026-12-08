"""Visual retrieval engine backed by Byaldi, with visual memory, deduplication, and filtering."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.config import GLOBAL_CONFIG, SystemConfig
from src.memory import VisualMemoryManager, compute_difference_hash, hamming_distance


@dataclass
class SearchResult:
    doc_id: int
    page_num: int
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)
    path: str | None = None
    explanation: str = ""
    visual_hash: str = ""
    collection: str = "default"
    tags: list[str] = field(default_factory=list)


@dataclass
class SearchResponse:
    results: list[SearchResult]
    query: str
    latency_ms: float
    total_candidates: int
    filtered_out: int
    index_name: str


class VisualRetriever:
    """Manages index creation, model loading, late-interaction search, and visual filtering."""

    def __init__(
        self,
        model_name: str = "vidore/colqwen2-v1.0",
        index_root: str = ".byaldi",
        mock: bool = False,
        config: SystemConfig | None = None,
        memory: VisualMemoryManager | None = None
    ):
        self.config = config or GLOBAL_CONFIG
        self.model_name = model_name
        self.index_root = Path(index_root)
        self.mock = mock
        self.memory = memory or VisualMemoryManager(self.config)
        self.rag = None
        self.index_name: str | None = None
        self.collection: list[Path] = []
        self._query_cache: dict[str, list[SearchResult]] = {}

    def ensure_index_exists(self, index_name: str) -> None:
        index_dir = self.index_root / index_name
        index_config = index_dir / "index_config.json.gz"
        if not index_dir.exists():
            raise FileNotFoundError(
                f"Index '{index_name}' was not found in '{self.index_root}'. "
                f"Create it first with: python scripts/index.py --input data/images --index-name {index_name} "
                f"--model {self.model_name} --overwrite"
            )
        if not index_config.exists():
            raise FileNotFoundError(
                f"Index '{index_name}' exists but is incomplete: missing '{index_config}'. "
                f"Rebuild it with: python scripts/index.py --input data/images --index-name {index_name} "
                f"--model {self.model_name} --overwrite"
            )

    def load(self, index_name: str) -> None:
        self.index_name = index_name
        if self.mock:
            # Sync directory in mock mode to populate collection
            self.collection = sorted(
                p for p in self.config.images_dir.rglob("*")
                if p.suffix.lower() in (self.config.supported_image_extensions + self.config.supported_doc_extensions)
            )
            return
        self.ensure_index_exists(index_name)
        from byaldi import RAGMultiModalModel
        self.rag = RAGMultiModalModel.from_index(index_name, index_root=str(self.index_root))

    def index(
        self,
        input_path: str,
        index_name: str,
        overwrite: bool = True,
        collection_name: str = "default",
        tags: list[str] | None = None
    ) -> None:
        self.index_name = index_name
        root = Path(input_path).resolve()
        
        # Sync with Visual Memory
        self.memory.sync_directory(root, collection=collection_name)
        
        all_exts = self.config.supported_image_extensions + self.config.supported_doc_extensions
        self.collection = sorted(p for p in root.rglob("*") if p.suffix.lower() in all_exts)
        
        if self.mock:
            return

        from byaldi import RAGMultiModalModel
        self.rag = RAGMultiModalModel.from_pretrained(self.model_name, index_root=str(self.index_root))
        self.rag.index(
            input_path=str(root),
            index_name=index_name,
            store_collection_with_index=False,
            overwrite=overwrite
        )

    def search(
        self,
        query: str,
        k: int = 5,
        collection_filter: str | None = None,
        min_score: float = 0.0,
        deduplicate: bool = True,
        max_hamming_dist: int = 4
    ) -> list[SearchResult]:
        """Performs visual retrieval with optional filtering and perceptual deduplication."""
        response = self.search_detailed(
            query=query,
            k=k,
            collection_filter=collection_filter,
            min_score=min_score,
            deduplicate=deduplicate,
            max_hamming_dist=max_hamming_dist
        )
        return response.results

    def search_detailed(
        self,
        query: str,
        k: int = 5,
        collection_filter: str | None = None,
        min_score: float = 0.0,
        deduplicate: bool = True,
        max_hamming_dist: int = 4
    ) -> SearchResponse:
        start_time = time.perf_counter()
        raw_candidates: list[SearchResult] = []

        if self.mock:
            terms = set(query.lower().split())
            scored = []
            for i, path in enumerate(self.collection):
                words = set(path.stem.lower().replace("_", " ").replace("-", " ").split())
                overlap = len(terms.intersection(words))
                # Base score proportional to term overlap
                score = float(overlap * 3.5) + 0.5 + 0.01 * (len(self.collection) - i)
                vhash = compute_difference_hash(path)
                doc = self.memory.documents.get(str(path.resolve()))
                coll = doc.collection if doc else "default"
                doc_tags = doc.tags if doc else []
                scored.append(SearchResult(
                    doc_id=i,
                    page_num=1,
                    score=score,
                    metadata={"path": str(path), "title": path.stem},
                    path=str(path),
                    explanation="mock visual heuristic",
                    visual_hash=vhash,
                    collection=coll,
                    tags=doc_tags
                ))
            raw_candidates = sorted(scored, key=lambda x: x.score, reverse=True)
        else:
            if self.rag is None:
                raise RuntimeError("No index loaded. Call load() or index() first.")
            # Retrieve more candidates if deduplication or filtering is requested
            fetch_k = max(k * 3, 20)
            raw = self.rag.search(query, k=fetch_k)
            for item in raw:
                metadata = dict(item.get("metadata") or {})
                path = metadata.get("path") or metadata.get("file_path")
                vhash = compute_difference_hash(path) if path else ""
                doc = self.memory.documents.get(str(Path(path).resolve())) if path else None
                coll = doc.collection if doc else "default"
                doc_tags = doc.tags if doc else []
                raw_candidates.append(SearchResult(
                    doc_id=int(item["doc_id"]),
                    page_num=int(item.get("page_num", 1)),
                    score=float(item["score"]),
                    metadata=metadata,
                    path=path,
                    visual_hash=vhash,
                    collection=coll,
                    tags=doc_tags
                ))

        total_candidates = len(raw_candidates)
        filtered_candidates: list[SearchResult] = []
        seen_hashes: list[str] = []

        for candidate in raw_candidates:
            # Score filter
            if candidate.score < min_score:
                continue

            # Collection filter
            if collection_filter and collection_filter != "Toutes" and candidate.collection != collection_filter:
                continue

            # Visual deduplication
            if deduplicate and candidate.visual_hash:
                is_duplicate = False
                for seen in seen_hashes:
                    if hamming_distance(candidate.visual_hash, seen) <= max_hamming_dist:
                        is_duplicate = True
                        break
                if is_duplicate:
                    continue
                seen_hashes.append(candidate.visual_hash)

            filtered_candidates.append(candidate)
            if len(filtered_candidates) >= k:
                break

        latency = (time.perf_counter() - start_time) * 1000.0
        return SearchResponse(
            results=filtered_candidates,
            query=query,
            latency_ms=latency,
            total_candidates=total_candidates,
            filtered_out=total_candidates - len(filtered_candidates),
            index_name=self.index_name or "demo"
        )
