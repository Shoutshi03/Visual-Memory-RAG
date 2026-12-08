"""Visual Memory Management: Cataloging, Perceptual Hashing, Session History, and Export."""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence
from PIL import Image

from src.config import GLOBAL_CONFIG, SystemConfig


def compute_difference_hash(image_path: str | Path, hash_size: int = 8) -> str:
    """Computes a difference hash (dHash) for visual deduplication using PIL."""
    try:
        with Image.open(image_path) as img:
            # Resize to (hash_size + 1, hash_size) and convert to grayscale (L)
            img = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
            pixels = list(img.getdata())
            
            diff = []
            for row in range(hash_size):
                row_start = row * (hash_size + 1)
                for col in range(hash_size):
                    left = pixels[row_start + col]
                    right = pixels[row_start + col + 1]
                    diff.append("1" if left > right else "0")
            binary_str = "".join(diff)
            # Convert binary string to hexadecimal
            return f"{int(binary_str, 2):0{hash_size * hash_size // 4}x}"
    except Exception:
        # Fallback to file sha256 prefix if image decoding fails
        hasher = hashlib.sha256()
        with open(image_path, "rb") as f:
            while chunk := f.read(65536):
                hasher.update(chunk)
        return hasher.hexdigest()[:16]


def hamming_distance(hex_hash1: str, hex_hash2: str) -> int:
    """Calculates bitwise Hamming distance between two hex hashes."""
    try:
        val1 = int(hex_hash1, 16)
        val2 = int(hex_hash2, 16)
        return bin(val1 ^ val2).count("1")
    except Exception:
        return 64


@dataclass
class VisualDocument:
    doc_id: str
    file_path: str
    file_name: str
    extension: str
    collection: str = "default"
    tags: list[str] = field(default_factory=list)
    width: int = 0
    height: int = 0
    visual_hash: str = ""
    file_size_bytes: int = 0
    created_at: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_file(cls, path: str | Path, collection: str = "default", tags: list[str] | None = None) -> VisualDocument:
        p = Path(path).resolve()
        tags = tags or []
        width, height = 0, 0
        vhash = ""
        file_size = 0
        
        try:
            file_size = p.stat().st_size
            if p.suffix.lower() in GLOBAL_CONFIG.supported_image_extensions:
                with Image.open(p) as img:
                    width, height = img.size
                vhash = compute_difference_hash(p)
            elif p.suffix.lower() == ".pdf":
                vhash = compute_difference_hash(p)
        except Exception:
            pass

        doc_id = hashlib.md5(f"{p.name}_{file_size}".encode()).hexdigest()[:12]
        return cls(
            doc_id=doc_id,
            file_path=str(p),
            file_name=p.name,
            extension=p.suffix.lower(),
            collection=collection,
            tags=tags,
            width=width,
            height=height,
            visual_hash=vhash,
            file_size_bytes=file_size,
        )


@dataclass
class QueryEvidence:
    rank: int
    doc_id: str
    file_name: str
    file_path: str
    score: float
    explanation_mode: str = "heuristic"
    bbox: tuple[float, float, float, float] | None = None


@dataclass
class ConversationTurn:
    turn_id: int
    timestamp: float
    query: str
    answer: str
    evidence: list[QueryEvidence] = field(default_factory=list)
    collection_filter: str | None = None
    k_requested: int = 5


class VisualMemoryManager:
    """Manages the visual document catalog, deduplication, and conversational memory."""

    def __init__(self, config: SystemConfig | None = None):
        self.config = config or GLOBAL_CONFIG
        self.catalog_file = self.config.memory_root / "catalog.json"
        self.history_file = self.config.memory_root / "history.json"
        self.documents: dict[str, VisualDocument] = {}
        self.history: list[ConversationTurn] = []
        self._load()

    def _load(self) -> None:
        if self.catalog_file.exists():
            try:
                with open(self.catalog_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    for item in data:
                        doc = VisualDocument(**item)
                        self.documents[doc.file_path] = doc
            except Exception:
                self.documents = {}

        if self.history_file.exists():
            try:
                with open(self.history_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    for item in data:
                        evidence_list = [QueryEvidence(**ev) for ev in item.get("evidence", [])]
                        item["evidence"] = evidence_list
                        self.history.append(ConversationTurn(**item))
            except Exception:
                self.history = []

    def save(self) -> None:
        self.config.memory_root.mkdir(parents=True, exist_ok=True)
        try:
            with open(self.catalog_file, "w", encoding="utf-8") as f:
                json.dump([asdict(doc) for doc in self.documents.values()], f, indent=2)
            with open(self.history_file, "w", encoding="utf-8") as f:
                json.dump([asdict(turn) for turn in self.history], f, indent=2)
        except Exception:
            pass

    def register_file(self, path: str | Path, collection: str = "default", tags: list[str] | None = None) -> VisualDocument:
        resolved = str(Path(path).resolve())
        if resolved in self.documents:
            doc = self.documents[resolved]
            if tags:
                for t in tags:
                    if t not in doc.tags:
                        doc.tags.append(t)
            return doc

        doc = VisualDocument.from_file(resolved, collection=collection, tags=tags)
        self.documents[resolved] = doc
        self.save()
        return doc

    def sync_directory(self, directory: str | Path, collection: str = "default") -> int:
        """Discovers and registers all visual documents in a directory."""
        dir_path = Path(directory)
        count = 0
        if not dir_path.exists():
            return count

        all_extensions = self.config.supported_image_extensions + self.config.supported_doc_extensions
        for file in sorted(dir_path.rglob("*")):
            if file.is_file() and file.suffix.lower() in all_extensions:
                self.register_file(file, collection=collection)
                count += 1
        return count

    def find_visual_duplicates(self, threshold_distance: int = 4) -> list[tuple[VisualDocument, VisualDocument, int]]:
        """Finds pairs of visually duplicate or near-identical images based on dHash Hamming distance."""
        duplicates: list[tuple[VisualDocument, VisualDocument, int]] = []
        doc_list = [d for d in self.documents.values() if d.visual_hash]
        
        for i in range(len(doc_list)):
            for j in range(i + 1, len(doc_list)):
                d1, d2 = doc_list[i], doc_list[j]
                if d1.visual_hash and d2.visual_hash:
                    dist = hamming_distance(d1.visual_hash, d2.visual_hash)
                    if dist <= threshold_distance:
                        duplicates.append((d1, d2, dist))
        return duplicates

    def record_turn(self, query: str, answer: str, evidence: list[QueryEvidence], collection_filter: str | None = None, k: int = 5) -> ConversationTurn:
        turn = ConversationTurn(
            turn_id=len(self.history) + 1,
            timestamp=time.time(),
            query=query,
            answer=answer,
            evidence=evidence,
            collection_filter=collection_filter,
            k_requested=k
        )
        self.history.append(turn)
        self.save()
        return turn

    def export_session_markdown(self) -> str:
        """Exports the interaction history and visual grounding as a Markdown report."""
        lines = [
            "# Rapport de Session - Visual-Memory-RAG",
            f"*Date d'export : {time.strftime('%Y-%m-%d %H:%M:%S')}*",
            f"*Nombre d'échanges mémorisés : {len(self.history)}*",
            f"*Documents catalogués : {len(self.documents)}*",
            "",
            "---",
            ""
        ]

        for turn in self.history:
            lines.append(f"## Question #{turn.turn_id}: {turn.query}")
            lines.append(f"*{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(turn.timestamp))}*")
            lines.append("")
            lines.append("### Réponse synthétisée :")
            lines.append(turn.answer)
            lines.append("")
            lines.append("### Preuves visuelles citées :")
            for ev in turn.evidence:
                lines.append(f"- **Rang #{ev.rank}** : `{ev.file_name}` (Score: {ev.score:.4f}, Mode: {ev.explanation_mode})")
            lines.append("")
            lines.append("---")
            lines.append("")

        return "\n".join(lines)

    def get_collections(self) -> list[str]:
        collections = {doc.collection for doc in self.documents.values()}
        return sorted(list(collections)) if collections else ["default"]

    def get_all_tags(self) -> list[str]:
        tags = set()
        for doc in self.documents.values():
            tags.update(doc.tags)
        return sorted(list(tags))
