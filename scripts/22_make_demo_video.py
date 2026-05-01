#!/usr/bin/env python
# scripts/22_make_demo_video.py
"""
Generate a 30-40 second MP4 demo for the CVPR-style class presentation.

Layout per frame: image on the left, two captions on the right (BEFORE in red
with hallucinated tokens highlighted, AFTER in green). Auto-advances every
~5 seconds. Includes a 3-second title card and a 4-second closing card.

Usage:
  python scripts/22_make_demo_video.py
"""
import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import imageio_ffmpeg  # ensures ffmpeg binary is available on Windows
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from PIL import Image

# Hand-picked strongest "fixed" examples from results/alpha_sweep/alpha_0.3.json
DEMO_EXAMPLES = [
    {"img_id": 421681, "halluc_word": "table"},
    {"img_id": 479057, "halluc_word": "sheep"},
    {"img_id": 580041, "halluc_word": "bus"},
    {"img_id": 138246, "halluc_word": "cow"},
    {"img_id": 197254, "halluc_word": "clock"},
    {"img_id": 331352, "halluc_word": "remote"},
]

FPS = 24
TITLE_SECS = 3
PER_EXAMPLE_SECS = 5
CLOSING_SECS = 4


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--alpha_json", default="results/alpha_sweep/alpha_0.3.json")
    p.add_argument("--image_root", default="results/figures/images")
    p.add_argument("--output", default="results/figures/demo.mp4")
    p.add_argument("--fps", type=int, default=FPS)
    return p.parse_args()


def _highlighted(caption: str, halluc_tokens: list[str], color):
    """Return a list of (text, color) pairs splitting the caption around
    hallucinated words for matplotlib text rendering."""
    out = []
    words = caption.split()
    halluc_set = {w.strip(".,;:!?").lower() for w in halluc_tokens}
    for w in words:
        clean = w.strip(".,;:!?").lower()
        if clean and clean in halluc_set:
            out.append((w, color))
        else:
            out.append((w, "black"))
    return out


def _wrap(text: str, width: int) -> list[str]:
    out = []
    line = ""
    for w in text.split():
        if len(line) + 1 + len(w) > width:
            out.append(line)
            line = w
        else:
            line = (line + " " + w).strip()
    if line:
        out.append(line)
    return out


def _render_text_block(ax, x, y, label, caption, halluc_tokens, label_color):
    """Render the BEFORE/AFTER block at (x, y) in axes coordinates.

    Style matches OPERA/VCD published demos:
      LABEL  (in coloured font)
      caption text on multiple wrapped lines (single text() call per line)
      hallucinated words inlined with a red caret marker so they're visible.
    """
    ax.text(x, y, label, fontsize=15, fontweight="bold",
            color=label_color, transform=ax.transAxes)

    halluc_set = {w.strip(".,;:!?").lower() for w in halluc_tokens}
    # Build the caption with hallucinated words wrapped in [[ ]] so they
    # visually pop without depending on inline coloured spans.
    marked_words = []
    for w in caption.split():
        clean = w.strip(".,;:!?").lower()
        if clean and clean in halluc_set:
            marked_words.append(f"⟦ {w} ⟧")
        else:
            marked_words.append(w)
    marked_caption = " ".join(marked_words)
    lines = _wrap(marked_caption, 50)

    line_h = 0.052
    cy = y - 0.075
    for line in lines:
        ax.text(x, cy, line, fontsize=14, color="black",
                transform=ax.transAxes, family="DejaVu Sans")
        cy -= line_h
    return cy


def _frame_for_example(ex, image_root, frame_idx):
    """Render one frame (image left, captions right). Returns RGB ndarray."""
    img_path = Path(image_root) / f"COCO_val2014_{ex['img_id']:012d}.jpg"
    img = Image.open(img_path).convert("RGB")

    fig = plt.figure(figsize=(16, 9), dpi=120)
    fig.patch.set_facecolor("white")

    # Image axis (left).
    ax_img = fig.add_axes([0.02, 0.08, 0.46, 0.84])
    ax_img.imshow(np.asarray(img))
    ax_img.set_xticks([]); ax_img.set_yticks([])
    for s in ax_img.spines.values():
        s.set_edgecolor("#cccccc"); s.set_linewidth(2)
    ax_img.set_title(f"COCO val2014 — image {ex['img_id']}", fontsize=12,
                     color="#555555", pad=8)

    # Caption axis (right).
    ax_cap = fig.add_axes([0.52, 0.05, 0.46, 0.9])
    ax_cap.set_xlim(0, 1); ax_cap.set_ylim(0, 1)
    ax_cap.set_xticks([]); ax_cap.set_yticks([])
    for s in ax_cap.spines.values():
        s.set_visible(False)

    # Top-of-right banner.
    ax_cap.text(0.5, 0.97, "MoE-LLaVA-StableLM-1.6B-4e",
                fontsize=11, ha="center", color="#666666",
                transform=ax_cap.transAxes)
    ax_cap.text(0.5, 0.93, "α-scale = 0.3 on SES experts {4, 17, 47}",
                fontsize=11, ha="center", color="#666666",
                transform=ax_cap.transAxes, fontstyle="italic")

    # BEFORE block.
    _render_text_block(ax_cap, 0.02, 0.84,
                       "BEFORE  (baseline)",
                       ex["before_caption"], ex["before_halluc"],
                       label_color="#c0392b")

    # AFTER block.
    _render_text_block(ax_cap, 0.02, 0.50,
                       "AFTER  (intervention, hallucinations removed)",
                       ex["after_caption"], ex["after_halluc"],
                       label_color="#27ae60")

    # Footer chip.
    ax_cap.text(0.02, 0.06,
                f"Hallucinated: {', '.join(ex['before_halluc']) or '(none)'}",
                fontsize=11, color="#c0392b",
                transform=ax_cap.transAxes, fontweight="bold")
    ax_cap.text(0.02, 0.02,
                f"After intervention: {', '.join(ex['after_halluc']) or '(none — fixed)'}",
                fontsize=11, color="#27ae60",
                transform=ax_cap.transAxes, fontweight="bold")

    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    rgb = rgba[..., :3].copy()
    plt.close(fig)
    return rgb


def _title_frame():
    fig = plt.figure(figsize=(16, 9), dpi=120)
    fig.patch.set_facecolor("#1c1c2e")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)

    ax.text(0.5, 0.62, "Expert-Routing as a Hallucination Signal",
            fontsize=34, fontweight="bold", color="white",
            ha="center", transform=ax.transAxes)
    ax.text(0.5, 0.52, "Mechanistic Probing of MoE Vision-Language Models",
            fontsize=20, color="#bbbbcc", ha="center",
            fontstyle="italic", transform=ax.transAxes)
    ax.text(0.5, 0.36, "Sabbir Ahmed   ·   Diego Djordjevic",
            fontsize=18, color="white", ha="center",
            transform=ax.transAxes)
    ax.text(0.5, 0.30, "CS 6384  ·  The University of Texas at Dallas",
            fontsize=14, color="#bbbbcc", ha="center",
            transform=ax.transAxes)

    ax.text(0.5, 0.14,
            "Demo: 6 baseline → α=0.3 intervention captions on COCO val2014",
            fontsize=15, color="#dddddd", ha="center",
            transform=ax.transAxes)

    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    rgb = rgba[..., :3].copy()
    plt.close(fig)
    return rgb


def _closing_frame():
    fig = plt.figure(figsize=(16, 9), dpi=120)
    fig.patch.set_facecolor("#1c1c2e")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)

    ax.text(0.5, 0.78, "Headline Numbers",
            fontsize=32, fontweight="bold", color="white",
            ha="center", transform=ax.transAxes)

    rows = [
        ("CHAIR-i (StableLM, 500 imgs)",       "0.0684 → 0.0528",     "−22.8%",  "#27ae60"),
        ("CHAIR-i (Phi2, 500 imgs)",           "0.0578 → 0.0547",     "−5.3%",   "#27ae60"),
        ("MME existence (StableLM)",           "180 → 190 / 200",     "+10",     "#27ae60"),
        ("Probe AUROC (StableLM, gate vec)",   "0.781",               "vs VAR 0.714", "#3498db"),
        ("Fluency F1 (grounded subset)",       "0.974",               "preserved", "#3498db"),
    ]
    y = 0.62
    for label, val, delta, color in rows:
        ax.text(0.05, y, label, fontsize=18, color="white",
                transform=ax.transAxes)
        ax.text(0.55, y, val, fontsize=18, color="#dddddd",
                fontweight="bold", transform=ax.transAxes)
        ax.text(0.85, y, delta, fontsize=18, color=color,
                fontweight="bold", transform=ax.transAxes)
        y -= 0.085

    ax.text(0.5, 0.10,
            "Single-pass, training-free intervention on MoE expert routing.",
            fontsize=14, color="#bbbbcc", ha="center",
            fontstyle="italic", transform=ax.transAxes)

    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    rgb = rgba[..., :3].copy()
    plt.close(fig)
    return rgb


def main():
    args = parse_args()

    print(f"[demo-mp4] loading {args.alpha_json}")
    data = json.load(open(args.alpha_json))
    by_id = {p["image_id"]: p for p in data["per_image"]}

    # Resolve cherry-picked examples against the per-image record.
    rendered = []
    for ex in DEMO_EXAMPLES:
        rec = by_id.get(ex["img_id"])
        if rec is None:
            print(f"[demo-mp4] WARNING: image {ex['img_id']} missing")
            continue
        rendered.append({
            "img_id": ex["img_id"],
            "before_caption":  rec["baseline"]["caption"],
            "before_halluc":   rec["baseline"]["hallucinated_tokens"],
            "after_caption":   rec["intervention"]["caption"],
            "after_halluc":    rec["intervention"]["hallucinated_tokens"],
        })
    print(f"[demo-mp4] rendering {len(rendered)} examples + title + closing")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fps = args.fps

    # Pin imageio to the bundled ffmpeg.
    import os
    os.environ["IMAGEIO_FFMPEG_EXE"] = imageio_ffmpeg.get_ffmpeg_exe()

    writer = imageio.get_writer(str(out_path), fps=fps, codec="libx264",
                                quality=8, macro_block_size=1)
    try:
        # Title card.
        title = _title_frame()
        for _ in range(TITLE_SECS * fps):
            writer.append_data(title)
        # Per-example frames.
        for ex in rendered:
            print(f"[demo-mp4]  rendering {ex['img_id']}")
            frame = _frame_for_example(ex, args.image_root, 0)
            for _ in range(PER_EXAMPLE_SECS * fps):
                writer.append_data(frame)
        # Closing card.
        closing = _closing_frame()
        for _ in range(CLOSING_SECS * fps):
            writer.append_data(closing)
    finally:
        writer.close()

    total_secs = TITLE_SECS + len(rendered) * PER_EXAMPLE_SECS + CLOSING_SECS
    print(f"[demo-mp4] wrote {out_path}  ({total_secs} sec @ {fps} fps)")


if __name__ == "__main__":
    main()
