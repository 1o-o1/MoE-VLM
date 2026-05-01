#!/usr/bin/env python
"""
Fix before_after.html: download referenced COCO images from DGX, then
regenerate the HTML with base64-embedded data URIs so it's fully standalone.
"""
import json
import sys
from pathlib import Path

import paramiko

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.viz.caption_highlight import write_before_after_html

import os

HOST = os.environ.get("DGX_HOST", "dgx.internal")
USER = os.environ.get("DGX_USER", "researcher")
PASS = os.environ.get("DGX_PASS")
if not PASS:
    sys.exit("DGX_PASS env var is not set. Export it (or use SSH key auth) before running.")

RESULTS = PROJECT_ROOT / "results"
PER_IMG = RESULTS / "intervention" / "per_image_records.json"
SUMMARY = RESULTS / "intervention" / "intervention_results.json"
IMG_DIR = RESULTS / "figures" / "images"
OUT_HTML = RESULTS / "figures" / "before_after.html"

IMG_DIR.mkdir(parents=True, exist_ok=True)


def main():
    records = json.loads(PER_IMG.read_text(encoding="utf-8"))
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))

    remote_paths = sorted({rec["image_path"] for rec in records})
    print(f"Need {len(remote_paths)} images")

    # SFTP download
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(HOST, username=USER, password=PASS, timeout=30)
    sftp = client.open_sftp()

    for i, rp in enumerate(remote_paths, 1):
        local = IMG_DIR / Path(rp).name
        if local.exists():
            continue
        try:
            sftp.get(rp, str(local))
            print(f"  [{i}/{len(remote_paths)}] {local.name}")
        except Exception as e:
            print(f"  [{i}/{len(remote_paths)}] FAILED {rp}: {e}")

    sftp.close()
    client.close()

    # Regenerate HTML with data URIs, pointing at the local images dir
    write_before_after_html(
        per_image_records=records,
        output_path=str(OUT_HTML),
        results_summary=summary,
        title="Expert Suppression: Before vs. After (64 hallucinated images)",
        images_as_data_uri=True,
        local_image_root=str(IMG_DIR),
    )
    print(f"Done. Open {OUT_HTML}")


if __name__ == "__main__":
    main()
