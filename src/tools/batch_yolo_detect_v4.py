#!/usr/bin/env python3
r"""
Clean V4 Step 1: Fast Local YOLO11m Panel Box Scanner ($0, zero VLM-cache disk reads)

Runs your trained YOLO11m v3 panel detector across all 972K PSS narrative pages
(or the full 1.2M manifest) locally on your RTX 4090, reading each JPG once with
ZERO legacy E:\vlm_cache JSON reads/writes.

Produces ONE compact, resumable JSONL file:
  - --output_jsonl (e.g. data/validated_panel_dataset_v1/v4_yolo11m_boxes.jsonl)
    Each line:
      {
        "canonical_id": "...",
        "image_path": "E:\\...",
        "width": 1988,
        "height": 3056,
        "num_panels": 6,
        "yolo_boxes_norm_1000": [[y1, x1, y2, x2], ...],
        "yolo_boxes_xywh": [[x, y, w, h], ...],
        "yolo_confs": [0.97, ...]
      }
  - Zero-panel / degenerate pages are logged to <output_stem>_skipped.jsonl.

This single ~180 MB (~40 MB gzipped) JSONL directly feeds BOTH:
  - Cloud Clean V4 (AWS Lambda + Lithops -> OpenRouter):
      src/version2/batch_som_v4_lithops.py
  - Local Solar V4 (llama-server / vLLM -> $0):
      src/tools/batch_som_recovery_v3.py --base_url http://localhost:8080/v1

Usage (single line):
    python src/tools/batch_yolo_detect_v4.py --weights E:\comic_runs\panel_yolo11m_v3\train3\weights\best.pt --manifest manifests/master_manifest_20251229.csv --pss_labels pss_labels_v1.json --output_jsonl data/validated_panel_dataset_v1/v4_yolo11m_boxes.jsonl --imgsz 768 --conf 0.45 --batch 32
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import sys
import csv
import json
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "tools"))

from build_validated_panel_dataset import passes_geometric_sanity
from batch_yolo_reconcile_v3 import (
    NARRATIVE_TYPES,
    _load_existing_ids_from_jsonl,
    sort_boxes_reading_order,
    xywh_to_norm1000_yxyx,
)


def main():
    parser = argparse.ArgumentParser(description="Clean V4: Fast local YOLO11m box scanner (JPG -> compact boxes JSONL).")
    parser.add_argument("--weights", type=str, required=True, help="Trained YOLO11m weights (e.g. best.pt)")
    parser.add_argument("--manifest", type=str, required=True, help="Master manifest CSV (canonical_id, absolute_image_path)")
    parser.add_argument("--pss_labels", type=str, default=None, help="Optional pss_labels_v1.json to restrict to narrative/story pages")
    parser.add_argument("--output_jsonl", type=str, default="data/validated_panel_dataset_v1/v4_yolo11m_boxes.jsonl")
    parser.add_argument("--conf", type=float, default=0.45, help="YOLO confidence threshold (0.45 optimal from v3 sweep)")
    parser.add_argument("--nms_iou", type=float, default=0.65, help="YOLO NMS IoU threshold")
    parser.add_argument("--imgsz", type=int, default=768)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    from ultralytics import YOLO

    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    skip_path = out_path.with_name(f"{out_path.stem}_skipped.jsonl")

    narrative_ids: Optional[Set[str]] = None
    if args.pss_labels:
        print(f"Loading PSS narrative filter: {args.pss_labels}")
        with open(args.pss_labels, "r", encoding="utf-8") as f:
            pss = json.load(f)
        narrative_ids = {cid for cid, ptype in pss.items() if ptype in NARRATIVE_TYPES}
        print(f"  {len(narrative_ids):,} narrative canonical_ids loaded")

    already_done = _load_existing_ids_from_jsonl(out_path) | _load_existing_ids_from_jsonl(skip_path)
    print(f"Resuming: {len(already_done):,} pages already recorded in output/skipped JSONLs")

    # Pure in-memory manifest filter (zero HDD stat calls at startup!)
    pages: List[Tuple[str, str]] = []
    with open(args.manifest, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cid = row["canonical_id"]
            if narrative_ids is not None and cid not in narrative_ids:
                continue
            if cid in already_done:
                continue
            pages.append((cid, row["absolute_image_path"]))
            if args.limit and len(pages) >= args.limit:
                break

    print(f"Pending pages for V4 YOLO11m box scan: {len(pages):,}")
    if not pages:
        print("Nothing pending. Done!")
        return

    model = YOLO(args.weights)
    counts = {"ok": 0, "skipped_zero": 0, "io_err": 0}

    with open(out_path, "a", encoding="utf-8") as out_f, open(skip_path, "a", encoding="utf-8") as skip_f:
        pbar = tqdm(range(0, len(pages), args.batch), desc="V4 YOLO11m Scan", unit="batch")
        for start in pbar:
            chunk = pages[start : start + args.batch]
            batch_cids: List[str] = []
            batch_paths: List[str] = []
            for cid, img_path in chunk:
                if not os.path.isfile(img_path):
                    counts["io_err"] += 1
                    skip_f.write(json.dumps({"canonical_id": cid, "image_path": img_path, "reason": "file_not_found"}) + "\n")
                    continue
                batch_cids.append(cid)
                batch_paths.append(img_path)

            if not batch_paths:
                continue

            try:
                results = model.predict(
                    source=batch_paths,
                    imgsz=args.imgsz,
                    conf=args.conf,
                    iou=args.nms_iou,
                    device=args.gpu,
                    half=True,
                    verbose=False,
                )
            except Exception:
                # Crash-proof per-image fallback if any single scan is corrupt
                results = []
                good_cids, good_paths = [], []
                for cid_i, p_i in zip(batch_cids, batch_paths):
                    try:
                        r_i = model.predict(
                            source=[p_i],
                            imgsz=args.imgsz,
                            conf=args.conf,
                            iou=args.nms_iou,
                            device=args.gpu,
                            half=True,
                            verbose=False,
                        )
                        results.append(r_i[0])
                        good_cids.append(cid_i)
                        good_paths.append(p_i)
                    except Exception:
                        counts["io_err"] += 1
                        skip_f.write(json.dumps({"canonical_id": cid_i, "image_path": p_i, "reason": "corrupt_image"}) + "\n")
                batch_cids, batch_paths = good_cids, good_paths

            for cid, img_path, res in zip(batch_cids, batch_paths, results):
                h, w = int(res.orig_shape[0]), int(res.orig_shape[1])
                if res.boxes is not None and len(res.boxes) > 0:
                    xyxy = res.boxes.xyxy.cpu().numpy()
                    confs = res.boxes.conf.cpu().numpy()
                    raw_items = [
                        ([float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])], float(c))
                        for b, c in zip(xyxy, confs)
                    ]
                else:
                    raw_items = []

                raw_xywh = [x[0] for x in raw_items]
                sorted_xywh = sort_boxes_reading_order(raw_xywh, float(h))
                ok_geom, geom_reason = passes_geometric_sanity(sorted_xywh, float(w), float(h))

                if not sorted_xywh or not ok_geom or len(sorted_xywh) > 16:
                    counts["skipped_zero"] += 1
                    skip_f.write(json.dumps({
                        "canonical_id": cid,
                        "image_path": img_path,
                        "width": w,
                        "height": h,
                        "raw_count": len(raw_xywh),
                        "reason": "empty" if not sorted_xywh else f"geom:{geom_reason}",
                    }) + "\n")
                    continue

                # Map confs cleanly onto reading-order sorted boxes
                conf_map = {tuple(b): c for b, c in raw_items}
                sorted_confs = [round(conf_map.get(tuple(b), 0.0), 4) for b in sorted_xywh]
                norm_1000 = [xywh_to_norm1000_yxyx(b, float(w), float(h)) for b in sorted_xywh]

                out_f.write(json.dumps({
                    "canonical_id": cid,
                    "image_path": img_path,
                    "width": w,
                    "height": h,
                    "num_panels": len(sorted_xywh),
                    "yolo_boxes_norm_1000": norm_1000,
                    "yolo_boxes_xywh": [[round(v, 2) for v in b] for b in sorted_xywh],
                    "yolo_confs": sorted_confs,
                }) + "\n")
                counts["ok"] += 1

            out_f.flush()
            skip_f.flush()
            pbar.set_postfix(ok=counts["ok"], skip=counts["skipped_zero"], err=counts["io_err"])

    print(f"\nV4 YOLO11m box scan complete: {counts}")
    print(f"  Boxes JSONL: {out_path}")
    print(f"  Skipped    : {skip_path}")


if __name__ == "__main__":
    main()
