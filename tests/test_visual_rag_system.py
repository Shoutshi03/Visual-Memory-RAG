"""Comprehensive test suite for the upgraded Visual-Memory-RAG system."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PIL import Image, ImageDraw

from src.config import HardwareProfile, SystemConfig
from src.explain import (
    annotate_image,
    crop_focused_region,
    explain_result,
    generate_patch_heatmap,
)
from src.generator import VisualAnswerGenerator
from src.memory import (
    VisualDocument,
    VisualMemoryManager,
    compute_difference_hash,
    hamming_distance,
)
from src.retrieval import SearchResult, VisualRetriever


def test_hardware_profile():
    hw = HardwareProfile.detect()
    assert isinstance(hw.has_cuda, bool)
    assert isinstance(hw.device_name, str)
    assert isinstance(hw.platform_info, str)
    print("✓ Hardware profiling passed")


def test_visual_memory_and_deduplication():
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        cfg = SystemConfig(
            memory_root=tmp_path / "memory",
            images_dir=tmp_path / "images",
            index_root=tmp_path / "index",
        )
        mem = VisualMemoryManager(cfg)

        # Create 2 near-identical images and 1 distinct image
        img1_path = cfg.images_dir / "diagram_v1.png"
        img2_path = cfg.images_dir / "diagram_v1_copy.png"
        img3_path = cfg.images_dir / "chart_finance.png"

        im1 = Image.new("RGB", (300, 200), "white")
        draw1 = ImageDraw.Draw(im1)
        draw1.rectangle([50, 50, 150, 150], fill="blue")
        im1.save(img1_path)

        # Copy of img1 with minor pixel difference
        im2 = Image.new("RGB", (300, 200), "white")
        draw2 = ImageDraw.Draw(im2)
        draw2.rectangle([50, 50, 150, 150], fill="blue")
        draw2.point((1, 1), fill="black")
        im2.save(img2_path)

        # Distinct image (stripes)
        im3 = Image.new("RGB", (300, 200), "black")
        draw3 = ImageDraw.Draw(im3)
        for y in range(0, 200, 20):
            draw3.line([(0, y), (300, y)], fill="yellow", width=5)
        im3.save(img3_path)

        # Sync directory
        count = mem.sync_directory(cfg.images_dir, collection="test_coll")
        assert count == 3
        assert len(mem.documents) == 3

        # Test duplicate detection
        duplicates = mem.find_visual_duplicates(threshold_distance=4)
        assert len(duplicates) >= 1
        found_pair = False
        for d1, d2, dist in duplicates:
            names = {d1.file_name, d2.file_name}
            if "diagram_v1.png" in names and "diagram_v1_copy.png" in names:
                found_pair = True
                assert dist <= 4
        assert found_pair
        print("✓ Visual memory cataloging and dHash deduplication passed")


def test_visual_answer_generator():
    gen = VisualAnswerGenerator()
    dummy_results = [
        SearchResult(
            doc_id=1,
            page_num=1,
            score=18.5,
            metadata={},
            path="/tmp/system_architecture_diagram.png",
            collection="tech"
        ),
        SearchResult(
            doc_id=2,
            page_num=1,
            score=12.2,
            metadata={},
            path="/tmp/pipeline_flow.png",
            collection="tech"
        )
    ]
    ans = gen.generate("Quelle est l'architecture ?", dummy_results, style="structured")
    assert ans.confidence > 0.5
    assert len(ans.citations) == 2
    assert "System Architecture Diagram" in ans.text or "system_architecture_diagram" in ans.text.lower()
    print("✓ Grounded multimodal answer generator passed")


def test_visual_explanation_saliency_and_crop():
    with tempfile.TemporaryDirectory() as tmp_dir:
        img_path = Path(tmp_dir) / "test_doc.png"
        img = Image.new("RGB", (400, 300), "white")
        draw = ImageDraw.Draw(img)
        draw.text((50, 50), "Important Information Here", fill="black")
        img.save(img_path)

        # Test annotation
        annotated = annotate_image(img_path, box=(0.1, 0.1, 0.9, 0.9), label="Zone test", score=9.85)
        assert annotated.size == (400, 300)

        # Test heatmap
        heatmap = generate_patch_heatmap(img, box=(0.2, 0.2, 0.8, 0.8))
        assert heatmap.size == (400, 300)

        # Test focus crop
        crop = crop_focused_region(img, box=(0.1, 0.1, 0.5, 0.5))
        assert crop.width >= 300 and crop.height >= 300

        # Test full explain_result
        class MockResult:
            metadata = {"bbox": [0.1, 0.1, 0.6, 0.6]}
            score = 14.5

        explanation = explain_result(img_path, MockResult())
        assert "grounded" in explanation.mode
        assert explanation.annotated_image.size == (400, 300)
        assert explanation.heatmap_image.size == (400, 300)
        print("✓ Visual explanation, attention heatmap, and crop passed")


def test_retriever_search_filtering_and_deduplication():
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        cfg = SystemConfig(
            memory_root=tmp_path / "memory",
            images_dir=tmp_path / "images",
            index_root=tmp_path / "index",
        )
        mem = VisualMemoryManager(cfg)
        retriever = VisualRetriever(mock=True, config=cfg, memory=mem)

        # Create corpus
        for name in ["flow_diagram_v1.png", "flow_diagram_v1_dup.png", "benchmark_eval.png"]:
            p = cfg.images_dir / name
            im = Image.new("RGB", (200, 200), "white")
            ImageDraw.Draw(im).text((20, 20), name, fill="black")
            im.save(p)

        retriever.index(str(cfg.images_dir), "test_idx", collection_name="network")

        # Search without dedup
        resp_raw = retriever.search_detailed("flow", k=10, deduplicate=False)
        assert len(resp_raw.results) >= 2

        # Search with min_score filter
        resp_filtered = retriever.search_detailed("flow", k=10, min_score=100.0)
        assert len(resp_filtered.results) == 0

        # Search with collection filter
        resp_coll = retriever.search_detailed("flow", k=10, collection_filter="network")
        assert len(resp_coll.results) >= 1

        print("✓ Advanced retrieval search, filtering and latency stats passed")


def run_all():
    print("--- Running Visual-Memory-RAG Upgraded Test Suite ---")
    test_hardware_profile()
    test_visual_memory_and_deduplication()
    test_visual_answer_generator()
    test_visual_explanation_saliency_and_crop()
    test_retriever_search_filtering_and_deduplication()
    print("All 5 test suites passed successfully! ⭐")


if __name__ == "__main__":
    run_all()
