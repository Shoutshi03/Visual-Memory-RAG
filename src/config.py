"""Configuration and hardware capability inspection for Visual-Memory-RAG."""
from __future__ import annotations

import os
import shutil
import platform
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class HardwareProfile:
    has_cuda: bool
    device_name: str
    cuda_version: str | None
    device_count: int
    poppler_installed: bool
    platform_info: str
    python_version: str

    @classmethod
    def detect(cls) -> HardwareProfile:
        has_cuda = False
        device_name = "CPU"
        cuda_version = None
        device_count = 0

        try:
            import torch
            has_cuda = torch.cuda.is_available()
            if has_cuda:
                device_count = torch.cuda.device_count()
                device_name = torch.cuda.get_device_name(0) if device_count > 0 else "CUDA"
                cuda_version = torch.version.cuda
        except Exception:
            pass

        poppler_installed = shutil.which("pdftoppm") is not None or shutil.which("pdfinfo") is not None

        return cls(
            has_cuda=has_cuda,
            device_name=device_name,
            cuda_version=cuda_version,
            device_count=device_count,
            poppler_installed=poppler_installed,
            platform_info=f"{platform.system()} {platform.release()} ({platform.machine()})",
            python_version=platform.python_version(),
        )


@dataclass
class SystemConfig:
    default_model: str = "vidore/colqwen2-v1.0"
    index_root: Path = field(default_factory=lambda: Path(".byaldi"))
    memory_root: Path = field(default_factory=lambda: Path("data/memory"))
    images_dir: Path = field(default_factory=lambda: Path("data/images"))
    cache_dir: Path = field(default_factory=lambda: Path(".cache/visual_rag"))
    supported_image_extensions: tuple[str, ...] = (
        ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"
    )
    supported_doc_extensions: tuple[str, ...] = (".pdf",)
    default_top_k: int = 5
    min_score_threshold: float = 0.0
    deduplication_threshold: float = 0.95

    def __post_init__(self):
        self.index_root = Path(self.index_root)
        self.memory_root = Path(self.memory_root)
        self.images_dir = Path(self.images_dir)
        self.cache_dir = Path(self.cache_dir)
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.memory_root.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)


GLOBAL_CONFIG = SystemConfig()
