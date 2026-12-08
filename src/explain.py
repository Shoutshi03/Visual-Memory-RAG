"""Patch-level visual explanation, attention heatmap synthesis, and high-resolution focus crop."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import math

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter


@dataclass
class VisualExplanation:
    annotated_image: Image.Image
    heatmap_image: Image.Image
    focused_crop: Image.Image
    box: tuple[float, float, float, float]
    mode: str
    confidence_label: str


def generate_patch_heatmap(
    image: Image.Image,
    box: tuple[float, float, float, float],
    intensity: float = 0.65
) -> Image.Image:
    """Generates a smooth visual saliency/attention heatmap centered around the identified box."""
    base = image.convert("RGBA")
    width, height = base.size
    x1, y1, x2, y2 = box
    if max(box) <= 1.0:
        x1, x2 = x1 * width, x2 * width
        y1, y2 = y1 * height, y2 * height

    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    rx = max((x2 - x1) / 1.5, width * 0.15)
    ry = max((y2 - y1) / 1.5, height * 0.15)

    # Create overlay mask with radial gradient
    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Draw gradient concentric ellipses (from warm red to transparent)
    steps = 15
    for i in range(steps, 0, -1):
        ratio = i / steps
        alpha = int(140 * (1.0 - ratio) * intensity)
        cur_rx = rx * (1.0 + ratio * 0.8)
        cur_ry = ry * (1.0 + ratio * 0.8)
        bbox = (cx - cur_rx, cy - cur_ry, cx + cur_rx, cy + cur_ry)
        # Saliency color: warm red/amber glow
        draw.ellipse(bbox, fill=(245, 90, 30, alpha))

    # Blur overlay slightly for smooth gradient
    overlay = overlay.filter(ImageFilter.GaussianBlur(radius=max(4, width // 80)))
    combined = Image.alpha_composite(base, overlay).convert("RGB")
    return combined


def crop_focused_region(
    image: Image.Image,
    box: tuple[float, float, float, float],
    padding_ratio: float = 0.15,
    target_min_dim: int = 360
) -> Image.Image:
    """Crops and zooms into the target bounding box with context padding."""
    width, height = image.size
    x1, y1, x2, y2 = box
    if max(box) <= 1.0:
        x1, x2 = x1 * width, x2 * width
        y1, y2 = y1 * height, y2 * height

    bw = x2 - x1
    bh = y2 - y1
    pad_x = bw * padding_ratio
    pad_y = bh * padding_ratio

    cx1 = max(0, int(x1 - pad_x))
    cy1 = max(0, int(y1 - pad_y))
    cx2 = min(width, int(x2 + pad_x))
    cy2 = min(height, int(y2 + pad_y))

    cropped = image.crop((cx1, cy1, cx2, cy2))
    cw, ch = cropped.size
    if cw < target_min_dim or ch < target_min_dim:
        scale = max(target_min_dim / max(1, cw), target_min_dim / max(1, ch))
        new_size = (int(cw * scale), int(ch * scale))
        cropped = cropped.resize(new_size, Image.Resampling.LANCZOS)

    # Add a subtle framing border
    draw = ImageDraw.Draw(cropped)
    draw.rectangle((0, 0, cropped.width - 1, cropped.height - 1), outline=(49, 103, 214), width=4)
    return cropped


def annotate_image(
    path: str | Path,
    box: tuple[float, float, float, float] | None = None,
    label: str = "zone pertinente",
    score: float | None = None
) -> Image.Image:
    """Draws a crisp bounding box, rounded label header, and visual cues."""
    image = Image.open(path).convert("RGB")
    width, height = image.size

    if box is None:
        box = (0.20, 0.20, 0.80, 0.80)
        label = f"{label} (heuristique)"
    elif score is not None:
        label = f"{label} · score={score:.3f}"

    x1, y1, x2, y2 = box
    if max(box) <= 1.0:
        x1, x2 = x1 * width, x2 * width
        y1, y2 = y1 * height, y2 * height

    draw = ImageDraw.Draw(image)
    border_width = max(3, width // 160)
    
    # Outer bounding box
    draw.rectangle((x1, y1, x2, y2), outline=(225, 40, 40), width=border_width)

    # Corner brackets for high-tech aesthetic
    corner_len = min(width, height) // 18
    # Top-left
    draw.line([(x1, y1), (x1 + corner_len, y1)], fill=(255, 220, 0), width=border_width + 2)
    draw.line([(x1, y1), (x1, y1 + corner_len)], fill=(255, 220, 0), width=border_width + 2)
    # Bottom-right
    draw.line([(x2, y2), (x2 - corner_len, y2)], fill=(255, 220, 0), width=border_width + 2)
    draw.line([(x2, y2), (x2, y2 - corner_len)], fill=(255, 220, 0), width=border_width + 2)

    # Label badge with rounded header
    badge_height = max(24, int(height * 0.045))
    badge_width = min(int(width * 0.55), max(160, len(label) * 9 + 20))
    by1 = max(0, int(y1 - badge_height))
    by2 = max(by1 + badge_height, int(y1))
    bx2 = min(width, int(x1 + badge_width))

    draw.rounded_rectangle((x1, by1, bx2, by2), radius=5, fill=(225, 40, 40))
    draw.text((x1 + 8, by1 + 4), label, fill=(255, 255, 255))

    return image


def explain_result(path: str | Path, result: object) -> VisualExplanation:
    """Full multimodal explanation generating annotated bounding box, attention heatmap, and focus crop."""
    metadata = getattr(result, "metadata", {}) or {}
    raw_box = metadata.get("bbox") or metadata.get("box")
    score = getattr(result, "score", None)

    is_custom_box = isinstance(raw_box, (list, tuple)) and len(raw_box) == 4
    if is_custom_box:
        box = tuple(raw_box)
        mode = "patch-level box (grounded)"
    else:
        box = (0.20, 0.20, 0.80, 0.80)
        mode = "heuristic fallback (central saliency)"

    img = Image.open(path).convert("RGB")
    annotated = annotate_image(path, box if is_custom_box else None, score=score)
    heatmap = generate_patch_heatmap(img, box)
    crop = crop_focused_region(img, box)

    conf_str = f"Score: {score:.4f}" if score is not None else "Recherche visuelle"

    return VisualExplanation(
        annotated_image=annotated,
        heatmap_image=heatmap,
        focused_crop=crop,
        box=box,
        mode=mode,
        confidence_label=conf_str
    )
