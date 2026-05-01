#!/usr/bin/env python
# scripts/23_build_slides.py
"""
Build the 5-minute CS 6384 presentation slide deck.

Layout (matching the 1 / 2 / 2 / 1 budget):
  1. Title                                      [10 sec]
  2. Problem & motivation                       [50 sec]   ← 1-min Intro block
  3. Method overview (pipeline diagram)         [30 sec]   ← Method block
  4. Probe + SES targets                        [45 sec]
  5. Soft α-scale vs SAFEx hard mask            [45 sec]
  6. Hero result: CHAIR-i drop, fluency held    [40 sec]   ← Results block
  7. Cross-model: StableLM vs Phi2              [35 sec]
  8. Demo video (auto-play)                     [40 sec]
  9. Limitations + contributions                [10 sec]   ← QA buffer

Outputs:
  results/figures/presentation.pptx
"""
import argparse
from pathlib import Path

from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.enum.shapes import MSO_SHAPE
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR


W, H = Inches(13.333), Inches(7.5)   # 16:9 widescreen

NAVY      = RGBColor(0x1c, 0x1c, 0x2e)
RED       = RGBColor(0xc0, 0x39, 0x2b)
GREEN     = RGBColor(0x27, 0xae, 0x60)
BLUE      = RGBColor(0x29, 0x80, 0xb9)
GREY      = RGBColor(0x55, 0x55, 0x55)
LIGHTGREY = RGBColor(0xee, 0xee, 0xf2)
WHITE     = RGBColor(0xff, 0xff, 0xff)
BLACK     = RGBColor(0x10, 0x10, 0x10)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="results/figures/presentation.pptx")
    p.add_argument("--demo_mp4", default="results/figures/demo.mp4")
    p.add_argument("--fig_dir",  default="results/figures")
    return p.parse_args()


def _add_blank(prs):
    return prs.slides.add_slide(prs.slide_layouts[6])  # blank


def _bg(slide, color=WHITE):
    bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, W, H)
    bg.fill.solid(); bg.fill.fore_color.rgb = color
    bg.line.fill.background()


def _add_text(slide, x, y, w, h, text, *, size=18, bold=False,
              color=BLACK, align=PP_ALIGN.LEFT, italic=False, font_name=None):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Emu(0)
    tf.margin_top = tf.margin_bottom = Emu(0)
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    if font_name:
        run.font.name = font_name
    return tb


def _add_bullets(slide, x, y, w, h, items, *, size=18, color=BLACK,
                 bullet_color=BLUE, bold_first=False):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Emu(0)
    for i, item in enumerate(items):
        if i == 0:
            p = tf.paragraphs[0]
        else:
            p = tf.add_paragraph()
        p.space_after = Pt(8)
        # bullet glyph
        bullet = p.add_run()
        bullet.text = "▸  "
        bullet.font.size = Pt(size)
        bullet.font.bold = True
        bullet.font.color.rgb = bullet_color
        # body text — supports inline emphasis via dict marker
        if isinstance(item, dict):
            text, emph = item["text"], item.get("emph", [])
            chunks = []
            cursor = text
            for tok in emph:
                idx = cursor.find(tok)
                if idx == -1:
                    continue
                chunks.append((cursor[:idx], False))
                chunks.append((cursor[idx:idx+len(tok)], True))
                cursor = cursor[idx+len(tok):]
            chunks.append((cursor, False))
            for chunk, is_emph in chunks:
                if not chunk:
                    continue
                run = p.add_run()
                run.text = chunk
                run.font.size = Pt(size)
                run.font.bold = is_emph
                run.font.color.rgb = bullet_color if is_emph else color
        else:
            run = p.add_run()
            run.text = item
            run.font.size = Pt(size)
            run.font.bold = bold_first
            run.font.color.rgb = color
    return tb


def _footer(slide, n, n_total):
    _add_text(slide, Inches(0.4), Inches(7.05), Inches(8.0), Inches(0.35),
              "Expert-Routing as a Hallucination Signal  ·  Sabbir Ahmed & Diego Djordjevic  ·  CS 6384",
              size=10, color=GREY)
    _add_text(slide, Inches(11.5), Inches(7.05), Inches(1.5), Inches(0.35),
              f"{n} / {n_total}", size=10, color=GREY, align=PP_ALIGN.RIGHT)


def _section_header(slide, kicker, title, color=BLUE):
    _add_text(slide, Inches(0.6), Inches(0.45), Inches(12), Inches(0.4),
              kicker.upper(), size=12, bold=True, color=color)
    _add_text(slide, Inches(0.6), Inches(0.85), Inches(12), Inches(0.7),
              title, size=30, bold=True, color=BLACK)


# ---------- Slides ----------

def slide_title(prs):
    s = _add_blank(prs)
    _bg(s, NAVY)
    _add_text(s, Inches(0.8), Inches(2.1), Inches(11.7), Inches(1.2),
              "Expert-Routing as a Hallucination Signal",
              size=44, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    _add_text(s, Inches(0.8), Inches(3.3), Inches(11.7), Inches(0.7),
              "Mechanistic Probing of MoE Vision-Language Models",
              size=24, color=RGBColor(0xbb, 0xbb, 0xcc), italic=True,
              align=PP_ALIGN.CENTER)
    _add_text(s, Inches(0.8), Inches(4.6), Inches(11.7), Inches(0.6),
              "Sabbir Ahmed   ·   Diego Djordjevic",
              size=22, color=WHITE, align=PP_ALIGN.CENTER)
    _add_text(s, Inches(0.8), Inches(5.2), Inches(11.7), Inches(0.5),
              "CS 6384 Computer Vision   ·   The University of Texas at Dallas",
              size=16, color=RGBColor(0xbb, 0xbb, 0xcc), align=PP_ALIGN.CENTER)
    _add_text(s, Inches(0.8), Inches(6.5), Inches(11.7), Inches(0.5),
              "Spring 2026",
              size=14, color=RGBColor(0x99, 0x99, 0xaa), align=PP_ALIGN.CENTER)


def slide_problem(prs, fig_dir):
    s = _add_blank(prs); _bg(s)
    _section_header(s, "Problem", "Vision-language models hallucinate objects.")

    _add_bullets(s, Inches(0.6), Inches(1.7), Inches(7.2), Inches(4.0), [
        {"text": "VLMs confidently describe objects that aren't in the image.",
         "emph": ["confidently", "aren't"]},
        "Real safety / reliability concern: false captions in medical, autonomous, accessibility settings.",
        {"text": "Mixture-of-Experts VLMs (MoE-LLaVA, Kimi-VL, DeepSeek-VL2) route every token through a small expert subset.",
         "emph": ["route every token"]},
        {"text": "Question: do hallucinated tokens activate a distinguishable expert-routing fingerprint?",
         "emph": ["routing fingerprint"]},
    ], size=17)

    # Right-side qualitative example — single before/after pair
    _add_text(s, Inches(8.2), Inches(1.6), Inches(4.8), Inches(0.4),
              "Example", size=14, bold=True, color=BLUE)
    img_path = Path(fig_dir) / "images" / "COCO_val2014_000000479057.jpg"
    if img_path.exists():
        s.shapes.add_picture(str(img_path), Inches(8.2), Inches(2.0),
                             width=Inches(4.5))
    _add_text(s, Inches(8.2), Inches(5.05), Inches(4.8), Inches(0.5),
              "Baseline:  \"A white and brown sheep is grazing…\"",
              size=12, color=RED, bold=True)
    _add_text(s, Inches(8.2), Inches(5.45), Inches(4.8), Inches(0.5),
              "(no sheep — there is a polar bear)",
              size=11, italic=True, color=GREY)
    _add_text(s, Inches(8.2), Inches(5.95), Inches(4.8), Inches(0.5),
              "After our intervention:  \"…brown animal is grazing…\"",
              size=12, color=GREEN, bold=True)

    _footer(s, 2, 9)


def slide_method(prs):
    s = _add_blank(prs); _bg(s)
    _section_header(s, "Method", "Probe routing → localise → intervene.")

    # Pipeline diagram with 5 boxes connected by arrows
    boxes = [
        ("1. Generate captions",         "MoE-LLaVA on 500 COCO val2014 imgs",                    BLUE),
        ("2. Cache routing",             "12×4 = 48 gate-weight vector per token (StableLM)",     BLUE),
        ("3. Linear probe",              "AUROC 0.78 separates hallucinated vs grounded tokens",  GREEN),
        ("4. SES (SAFEx) bootstrap",     "Stable expert set across 1000 resamples (π ≥ 0.95)",    GREEN),
        ("5. Soft α-scale intervention", "Multiply target experts' combine_weights by α at inference", RED),
    ]
    bx = Inches(0.7); by = Inches(1.85)
    bw = Inches(2.32); bh = Inches(1.45)
    gap = Inches(0.18)
    for i, (title, sub, col) in enumerate(boxes):
        x = bx + (bw + gap) * i
        rect = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, by, bw, bh)
        rect.fill.solid(); rect.fill.fore_color.rgb = LIGHTGREY
        rect.line.color.rgb = col
        rect.line.width = Pt(2.5)
        # title
        tf = rect.text_frame
        tf.margin_left = Emu(60000); tf.margin_right = Emu(60000)
        tf.margin_top = Emu(40000); tf.margin_bottom = Emu(40000)
        tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.TOP
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run(); r.text = title
        r.font.bold = True; r.font.size = Pt(13); r.font.color.rgb = col
        # body
        p2 = tf.add_paragraph(); p2.alignment = PP_ALIGN.CENTER
        p2.space_before = Pt(6)
        r2 = p2.add_run(); r2.text = sub
        r2.font.size = Pt(11); r2.font.color.rgb = BLACK
        # arrow to next
        if i < len(boxes) - 1:
            ax = x + bw + Emu(20000)
            ay = by + bh / 2 - Inches(0.12)
            arrow = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, ax, ay,
                                       gap - Inches(0.04), Inches(0.24))
            arrow.fill.solid(); arrow.fill.fore_color.rgb = GREY
            arrow.line.fill.background()

    _add_bullets(s, Inches(0.7), Inches(3.7), Inches(12.0), Inches(2.6), [
        {"text": "Adapt SAFEx (NeurIPS 2025) from safety to hallucination — same SES primitive, new target metric.",
         "emph": ["same SES primitive, new target metric"]},
        {"text": "Single-pass, training-free: hooks on TopKGate.forward; no model fine-tuning, no extra parameters.",
         "emph": ["training-free", "no model fine-tuning"]},
        {"text": "Soft α-scale ∈ [0, 1] is our novel primitive: less destructive than SAFEx hard masking; preserves polysemantic experts.",
         "emph": ["α-scale ∈ [0, 1]", "less destructive"]},
    ], size=15)

    _footer(s, 3, 9)


def slide_probe(prs, fig_dir):
    s = _add_blank(prs); _bg(s)
    _section_header(s, "Method · routing carries hallucination signal", "Linear probe over MoE gate vectors.")

    img = Path(fig_dir) / "expert_dossier.png"
    if img.exists():
        s.shapes.add_picture(str(img), Inches(0.4), Inches(1.7), width=Inches(7.6))

    _add_text(s, Inches(8.2), Inches(1.7), Inches(4.8), Inches(0.4),
              "Probe head-to-head", size=14, bold=True, color=BLUE)

    # Mini table with 3-classifier head-to-head
    rows = [
        ("Classifier",     "AUROC CV",  "AUROC hold"),
        ("LogReg (used)",  "0.723 ± 0.04", "0.781"),
        ("LightGBM",       "0.742 ± 0.09", "0.773"),
        ("MLP-64-32",      "0.479 ± 0.04", "0.396"),
        ("VAR (Jiang '25)","0.698",        "0.714"),
    ]
    table = s.shapes.add_table(rows=len(rows), cols=3,
                               left=Inches(8.2), top=Inches(2.15),
                               width=Inches(4.8), height=Inches(2.05)).table
    for i, row in enumerate(rows):
        for j, txt in enumerate(row):
            cell = table.cell(i, j)
            cell.text = txt
            for para in cell.text_frame.paragraphs:
                for run in para.runs:
                    run.font.size = Pt(11)
                    run.font.bold = (i == 0 or "used" in txt)
                    run.font.color.rgb = BLUE if i == 0 else BLACK

    _add_text(s, Inches(8.2), Inches(4.40), Inches(4.8), Inches(0.4),
              "SES survivors (StableLM, π ≥ 0.95)", size=14, bold=True, color=BLUE)
    _add_bullets(s, Inches(8.2), Inches(4.8), Inches(4.8), Inches(2.0), [
        {"text": "L1 · E0 — scene composition", "emph": ["L1 · E0", "scene"]},
        {"text": "L4 · E1 — spatial scaffold (0% COCO-hit)", "emph": ["L4 · E1", "scaffold"]},
        {"text": "L11 · E3 — terminal noun phrase", "emph": ["L11 · E3", "terminal noun phrase"]},
    ], size=13)

    _footer(s, 4, 9)


def slide_intervention(prs, fig_dir):
    s = _add_blank(prs); _bg(s)
    _section_header(s, "Method · intervention", "Soft α-scale beats SAFEx hard mask.")

    img = Path(fig_dir) / "primitive_target_grid.png"
    if img.exists():
        s.shapes.add_picture(str(img), Inches(0.4), Inches(1.7), width=Inches(8.6))

    _add_bullets(s, Inches(9.2), Inches(1.85), Inches(4.0), Inches(5.2), [
        {"text": "Hard mask (SAFEx): set expert logit to −∞ then renormalise top-2.",
         "emph": ["−∞"]},
        {"text": "Soft scale (ours): multiply combine_weights by α ∈ [0, 1).",
         "emph": ["combine_weights × α"]},
        {"text": "α = 0.3 on full SES set ⇒ −22.8% CHAIR-i — beats SAFEx (−7.5%).",
         "emph": ["−22.8%", "−7.5%"]},
        {"text": "Soft is super-additive across targets; hard is sub-additive.",
         "emph": ["super-additive", "sub-additive"]},
        {"text": "Primitives prefer different targets (red cell: soft on {17} hurts).",
         "emph": ["different targets"]},
    ], size=13)

    _footer(s, 5, 9)


def slide_hero_results(prs, fig_dir):
    s = _add_blank(prs); _bg(s)
    _section_header(s, "Results · headline", "−22.8% CHAIR-i with fluency held.")

    img = Path(fig_dir) / "two_model_results.png"
    if img.exists():
        s.shapes.add_picture(str(img), Inches(0.6), Inches(1.6), width=Inches(12.1))

    _add_bullets(s, Inches(0.7), Inches(5.2), Inches(12.0), Inches(2.0), [
        {"text": "500 COCO val2014 images, single forward pass, fluency F1 0.974 (StableLM) / 0.985 (Phi2).",
         "emph": ["single forward pass"]},
        {"text": "MME-Hallucination existence: +10 subscore on StableLM (180 → 190) — held out from target selection.",
         "emph": ["+10 subscore"]},
        {"text": "Comparable in spirit to OPERA (−16% on LLaVA-1.5) and VCD (+9 MME existence on LLaVA-1.5) on dense models.",
         "emph": ["OPERA", "VCD"]},
    ], size=14)

    _footer(s, 6, 9)


def slide_cross_model(prs, fig_dir):
    s = _add_blank(prs); _bg(s)
    _section_header(s, "Results · cross-model", "Layer 4 hits in BOTH MoE-LLaVA models.")

    # Cross-model comparison table
    rows = [
        ("",                  "StableLM-1.6B-4e",    "Phi2-2.7B-4e"),
        ("MoE layers / cells", "12 / 48",            "16 / 64"),
        ("Probe AUROC (hold)", "0.781",              "0.673  (LightGBM 0.729)"),
        ("Native CHAIR-i",     "0.0684",             "0.0578"),
        ("SES set",            "{4, 17, 47}",        "{14, 19, 31}"),
        ("SES layers",         "L1, L4, L11",        "L3, L4, L7"),
        ("α=0.3 ΔCHAIR-i",     "−22.8%",             "−5.3%"),
        ("Fluency F1",         "0.974",              "0.985"),
    ]
    table = s.shapes.add_table(rows=len(rows), cols=3,
                               left=Inches(0.7), top=Inches(1.7),
                               width=Inches(7.5), height=Inches(4.0)).table
    for i, row in enumerate(rows):
        for j, txt in enumerate(row):
            cell = table.cell(i, j)
            cell.text = txt
            for para in cell.text_frame.paragraphs:
                for run in para.runs:
                    run.font.size = Pt(13)
                    run.font.bold = (i == 0 or j == 0)
                    if i == 0:
                        run.font.color.rgb = BLUE
                    elif "L4" in txt or "−22.8" in txt or "−5.3" in txt:
                        run.font.color.rgb = GREEN if "%" in txt else BLACK
                        if "L4" in txt and i == 5:
                            run.font.bold = True
                            run.font.color.rgb = GREEN

    _add_text(s, Inches(8.5), Inches(1.7), Inches(4.5), Inches(0.4),
              "What this gives us", size=14, bold=True, color=BLUE)
    _add_bullets(s, Inches(8.5), Inches(2.1), Inches(4.5), Inches(5.0), [
        {"text": "Routing-based hallucination signal exists in BOTH models.",
         "emph": ["BOTH"]},
        {"text": "Different cells but Layer 4 fires in both — structural, not parameter-specific.",
         "emph": ["Layer 4 fires in both", "structural"]},
        {"text": "Effect size scales with native hallucination rate (Phi2 hallucinates less natively).",
         "emph": ["scales with"]},
        {"text": "Phi2 has distributed signal — LightGBM beats LogReg by +5.6 holdout AUROC.",
         "emph": ["distributed", "+5.6"]},
    ], size=13)

    _footer(s, 7, 9)


def slide_demo(prs, demo_mp4, fig_dir):
    s = _add_blank(prs); _bg(s)
    _section_header(s, "Results · demo", "Six baseline → α=0.3 captions on COCO.")

    if Path(demo_mp4).exists():
        # Embed the MP4 with auto-play. python-pptx adds the movie shape;
        # PowerPoint plays it inline at the slide's specified rectangle.
        try:
            poster = Path(fig_dir) / "demo_preview_ex1.png"
            poster_path = str(poster) if poster.exists() else None
            s.shapes.add_movie(demo_mp4,
                               left=Inches(1.5), top=Inches(1.7),
                               width=Inches(10.3), height=Inches(5.2),
                               poster_frame_image=poster_path,
                               mime_type="video/mp4")
        except Exception as e:
            # Fallback: add a still + caption pointing to the file.
            poster = Path(fig_dir) / "demo_preview_ex1.png"
            if poster.exists():
                s.shapes.add_picture(str(poster), Inches(2.0), Inches(1.8),
                                     width=Inches(9.3))
            _add_text(s, Inches(2.0), Inches(6.4), Inches(9.3), Inches(0.5),
                      f"(video file: {demo_mp4})", size=11, italic=True,
                      color=GREY, align=PP_ALIGN.CENTER)
    else:
        _add_text(s, Inches(1.5), Inches(3.5), Inches(10.3), Inches(0.6),
                  "demo.mp4 not found — run scripts/22_make_demo_video.py",
                  size=18, color=RED, align=PP_ALIGN.CENTER)

    _add_text(s, Inches(0.7), Inches(7.0), Inches(11.5), Inches(0.4),
              "Title (3s) · 6 examples × 5s · headline card (4s)  =  37 s total",
              size=11, color=GREY, italic=True, align=PP_ALIGN.CENTER)

    _footer(s, 8, 9)


def slide_conclusion(prs):
    s = _add_blank(prs); _bg(s)
    _section_header(s, "Conclusion", "Three contributions, two honest limitations.")

    _add_text(s, Inches(0.7), Inches(1.85), Inches(12), Inches(0.4),
              "Contributions", size=18, bold=True, color=GREEN)
    _add_bullets(s, Inches(0.7), Inches(2.25), Inches(12), Inches(2.4), [
        {"text": "First MoE expert-routing analysis of object hallucination in vision-language models.",
         "emph": ["First"]},
        {"text": "Soft α-scale primitive: super-additive across SES targets where SAFEx hard masking is sub-additive.",
         "emph": ["Soft α-scale"]},
        {"text": "Cross-model finding — Layer 4 of MoE-LLaVA is the consistent hallucination-decision layer across two model sizes.",
         "emph": ["Layer 4 of MoE-LLaVA is the consistent hallucination-decision layer"]},
    ], size=15)

    _add_text(s, Inches(0.7), Inches(4.7), Inches(12), Inches(0.4),
              "Honest limitations", size=18, bold=True, color=RED)
    _add_bullets(s, Inches(0.7), Inches(5.1), Inches(12), Inches(1.8), [
        {"text": "Targeted scalpel: same intervention hurts MME position/count subtasks (mechanistically predicted by expert dossier).",
         "emph": ["Targeted scalpel"]},
        {"text": "OPERA / VCD baselines cited from published numbers — we did not port them to MoE-LLaVA (future work).",
         "emph": ["future work"]},
    ], size=15)

    _add_text(s, Inches(0.7), Inches(6.85), Inches(12), Inches(0.4),
              "Code + AUDIT.md + all results: results/, docs/AUDIT.md (40+ scripts, 11 figures, every number reproducible).",
              size=12, italic=True, color=GREY)

    _footer(s, 9, 9)


def main():
    args = parse_args()
    prs = Presentation()
    prs.slide_width = W; prs.slide_height = H

    slide_title(prs)
    slide_problem(prs, args.fig_dir)
    slide_method(prs)
    slide_probe(prs, args.fig_dir)
    slide_intervention(prs, args.fig_dir)
    slide_hero_results(prs, args.fig_dir)
    slide_cross_model(prs, args.fig_dir)
    slide_demo(prs, args.demo_mp4, args.fig_dir)
    slide_conclusion(prs)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out))
    print(f"Wrote {out}  ({len(prs.slides)} slides)")


if __name__ == "__main__":
    main()
