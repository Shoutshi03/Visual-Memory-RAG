from pathlib import Path
import sys
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from src.explain import annotate_image
from src.retrieval import VisualRetriever


def test_mock_search_and_annotation(tmp_path: Path):
    corpus = tmp_path / "images"
    corpus.mkdir()
    image_path = corpus / "data_flow_diagram.png"
    image = Image.new("RGB", (320, 200), "white")
    ImageDraw.Draw(image).text((40, 80), "data flow", fill="black")
    image.save(image_path)

    retriever = VisualRetriever(mock=True)
    retriever.index(str(corpus), "test")
    results = retriever.search("data flow", k=1)
    assert results and results[0].path == str(image_path)
    annotated = annotate_image(image_path)
    assert annotated.size == (320, 200)


def test_missing_index_reports_clear_error(tmp_path: Path):
    index_root = tmp_path / ".byaldi"
    retriever = VisualRetriever(index_root=str(index_root))

    try:
        retriever.load("demo")
    except FileNotFoundError as exc:
        message = str(exc)
        assert "demo" in message
        assert ".byaldi" in message
        assert "python scripts/index.py" in message
    else:
        raise AssertionError("Expected a FileNotFoundError when the persisted index is missing")
