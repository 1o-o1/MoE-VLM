#!/usr/bin/env python
# scripts/09_var_baseline.py
"""
Head-to-head baseline: VAR (Visual Attention Ratio, Jiang et al. CVPR 2025)
vs the routing-expert probe.

For each image in the probe's caption set we re-run MoE-LLaVA with attention
capture, compute per-(generated-subword, layer, head) image-attention mass,
reduce it via head-averaging and the paper's mid-layer slice, and align to
the same subword-level grounded/hallucinated labels used in Phase 1+2. We
then train two logistic probes:

  (a) VAR-scalar     — 1 feature  per subword (head+slice-mean image mass)
  (b) VAR-layerwise  — Ls feats   per subword (head-mean mass per layer in the slice)

and emit results/head_to_head.json with AUROC & F1 for each, next to the
already-produced routing-expert AUROC (0.78) from results/probe/metrics.json.

Usage (DGX):
  python scripts/09_var_baseline.py \
      --model_path LanguageBind/MoE-LLaVA-StableLM-1.6B-4e \
      --captions_json results/captions/captions.json \
      --output_dir    results/var \
      --n_images 500
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from src.baselines.var import layer_slice_for_model
from src.data.dataset_builder import _subword_to_word_labels
from src.models.moe_llava_wrapper import MoELLaVAWrapper
from src.models.tokenizer_loader import load_moe_llava_tokenizer
from src.probing.linear_probe import HallucinationProbe


PROMPT = "Please describe this image in one sentence, naming the objects you see."


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True)
    p.add_argument("--captions_json", required=True,
                   help="Phase 1 output; each record needs image_id, image_path, token_labels.")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--n_images", type=int, default=500)
    p.add_argument("--max_new_tokens", type=int, default=64)
    p.add_argument("--routing_metrics_json", default="results/probe/metrics.json")
    return p.parse_args()


def _label_to_int(label: str) -> int | None:
    if label == "hallucinated":
        return 1
    if label == "grounded":
        return 0
    return None  # skip neutral


def _aligned_features(
    image_mass: np.ndarray,              # (n_gen, L, H)
    text: str,
    tokenizer,
    token_labels: dict[str, str],
    layer_slice: slice,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build per-subword (scalar, layerwise, label) rows.
    Returns:
      scalar_feats    (n_valid, 1)
      layer_feats     (n_valid, Ls)
      y               (n_valid,)  int {0,1}
    """
    n_gen, n_layers, _n_heads = image_mass.shape
    if n_gen == 0 or n_layers == 0:
        return (np.zeros((0, 1), np.float32),
                np.zeros((0, layer_slice.stop - layer_slice.start), np.float32),
                np.zeros((0,), np.int64))

    labels = _subword_to_word_labels(text, tokenizer, token_labels)
    n = min(len(labels), n_gen)
    if n == 0:
        return (np.zeros((0, 1), np.float32),
                np.zeros((0, layer_slice.stop - layer_slice.start), np.float32),
                np.zeros((0,), np.int64))

    head_mean = image_mass[:n].mean(axis=2)          # (n, L)
    sliced = head_mean[:, layer_slice]               # (n, Ls)
    scalar = sliced.mean(axis=1, keepdims=True)      # (n, 1)

    keep_scalar, keep_layer, keep_y = [], [], []
    for i in range(n):
        yi = _label_to_int(labels[i])
        if yi is None:
            continue
        keep_scalar.append(scalar[i])
        keep_layer.append(sliced[i])
        keep_y.append(yi)

    if not keep_y:
        return (np.zeros((0, 1), np.float32),
                np.zeros((0, layer_slice.stop - layer_slice.start), np.float32),
                np.zeros((0,), np.int64))
    return (np.stack(keep_scalar).astype(np.float32),
            np.stack(keep_layer).astype(np.float32),
            np.asarray(keep_y, dtype=np.int64))


def main() -> None:
    args = parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    with open(args.captions_json) as f:
        cap_data = json.load(f)
    records = cap_data["results"]
    if args.n_images and args.n_images < len(records):
        records = records[: args.n_images]

    model = MoELLaVAWrapper()
    model.load(args.model_path)
    tokenizer = load_moe_llava_tokenizer(args.model_path)

    # Infer layer-slice from an initial run, then stick with it.
    layer_slice: slice | None = None

    scalar_rows: list[np.ndarray] = []
    layer_rows: list[np.ndarray] = []
    y_rows: list[np.ndarray] = []

    per_image_cache = []
    n_skipped = 0

    for rec in tqdm(records, desc="VAR extraction"):
        try:
            out_dict = model.generate_with_attention(
                rec["image_path"], PROMPT, max_new_tokens=args.max_new_tokens,
            )
        except Exception as e:  # noqa: BLE001
            print(f"[var] skip image_id={rec.get('image_id')}: {e}")
            n_skipped += 1
            continue

        image_mass = out_dict["image_mass"]
        text = out_dict["text"]
        if image_mass.size == 0 or not text:
            n_skipped += 1
            continue

        if layer_slice is None:
            layer_slice = layer_slice_for_model(int(image_mass.shape[1]))
            print(f"[var] n_layers={image_mass.shape[1]} → layer_slice={layer_slice}")

        s_f, l_f, y = _aligned_features(
            image_mass, text, tokenizer, rec["token_labels"], layer_slice,
        )
        if y.size == 0:
            continue
        scalar_rows.append(s_f)
        layer_rows.append(l_f)
        y_rows.append(y)

        per_image_cache.append({
            "image_id": rec["image_id"],
            "n_gen": int(out_dict["n_gen"]),
            "n_labelled": int(y.size),
            "n_hallucinated": int((y == 1).sum()),
            "text": text,
        })

    if not scalar_rows:
        raise SystemExit("VAR extraction produced zero rows; check attention capture.")

    X_scalar = np.concatenate(scalar_rows, axis=0)
    X_layer = np.concatenate(layer_rows, axis=0)
    y = np.concatenate(y_rows, axis=0)
    print(f"[var] final dataset: n={y.size}  hal={int(y.sum())}  grd={int((y == 0).sum())}")

    # Train two probes.
    probe_s = HallucinationProbe()
    m_scalar = probe_s.fit(X_scalar, y)
    probe_l = HallucinationProbe()
    m_layer = probe_l.fit(X_layer, y)

    # Load routing AUROC for comparison.
    routing_metrics = {}
    rp = Path(args.routing_metrics_json)
    if rp.exists():
        routing_metrics = json.loads(rp.read_text())

    report = {
        "n_images_processed": len(per_image_cache),
        "n_images_skipped": n_skipped,
        "n_subwords_total": int(y.size),
        "n_hallucinated": int(y.sum()),
        "n_grounded": int((y == 0).sum()),
        "layer_slice": {
            "start": layer_slice.start if layer_slice else None,
            "stop": layer_slice.stop if layer_slice else None,
        },
        "var_scalar": m_scalar,
        "var_layerwise": m_layer,
        "routing_probe_reference": {
            "auroc": routing_metrics.get("auroc"),
            "auroc_cv_mean": routing_metrics.get("auroc_cv_mean"),
            "f1": routing_metrics.get("f1"),
            "accuracy": routing_metrics.get("accuracy"),
        },
    }
    with open(out / "head_to_head.json", "w") as f:
        json.dump(report, f, indent=2)
    with open(out / "per_image_cache.json", "w") as f:
        json.dump(per_image_cache, f, indent=2)

    # Save the raw feature tensors too, for any downstream analysis.
    np.savez(
        out / "var_features.npz",
        X_scalar=X_scalar, X_layer=X_layer, y=y,
    )

    print(f"VAR-scalar     AUROC={m_scalar['auroc']:.4f}  CV={m_scalar['auroc_cv_mean']:.4f}")
    print(f"VAR-layerwise  AUROC={m_layer['auroc']:.4f}  CV={m_layer['auroc_cv_mean']:.4f}")
    print(f"Routing probe (ref) AUROC={routing_metrics.get('auroc')}")
    print(f"Saved {out / 'head_to_head.json'}")


if __name__ == "__main__":
    main()
