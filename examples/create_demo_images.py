from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).parents[1] / "data" / "images"
OUT.mkdir(parents=True, exist_ok=True)

slides = [
    ("data_flow_diagram.png", "DATA FLOW", [(60, 115, 220, 165), (380, 115, 540, 165)], "Ingest  →  Retrieve  →  Answer"),
    ("model_architecture.png", "MODEL ARCHITECTURE", [(90, 100, 240, 170), (360, 100, 510, 170)], "Vision encoder  →  Late interaction"),
    ("evaluation_chart.png", "EVALUATION", [(90, 80, 160, 190), (210, 60, 280, 190), (330, 110, 400, 190)], "Recall@5   MRR   Latency"),
]
for filename, title, boxes, subtitle in slides:
    image = Image.new("RGB", (640, 260), "#f7f8fb")
    draw = ImageDraw.Draw(image)
    draw.text((32, 22), title, fill="#16233b")
    for x1, y1, x2, y2 in boxes:
        draw.rounded_rectangle((x1, y1, x2, y2), 12, outline="#3167d6", width=5, fill="#dce8ff")
    draw.text((38, 215), subtitle, fill="#28364f")
    image.save(OUT / filename)
    print(OUT / filename)
