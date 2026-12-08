from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).parents[1]))
from PIL import Image, ImageDraw
from src.explain import annotate_image
from src.retrieval import VisualRetriever

with tempfile.TemporaryDirectory() as directory:
    corpus = Path(directory) / "images"
    corpus.mkdir()
    path = corpus / "data_flow_diagram.png"
    image = Image.new("RGB", (320, 200), "white")
    ImageDraw.Draw(image).text((40, 80), "data flow", fill="black")
    image.save(path)
    retriever = VisualRetriever(mock=True)
    retriever.index(str(corpus), "smoke")
    results = retriever.search("data flow", 1)
    assert results and results[0].path == str(path)
    assert annotate_image(path).size == (320, 200)
print("smoke ok")
