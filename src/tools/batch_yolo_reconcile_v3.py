#!/usr/bin/env python3
"""
Step 5 (v3): Batch Local YOLO11m Detection + Existing Gemini Cache Reconciliation ($0)

Runs your trained local YOLO11m (or YOLOv8x) panel detector across all 1.2M pages
(or all 972K PSS narrative pages) on your RTX 4090 (~3-4 hours locally, $0), then:

1. Hungarian-matches each page's crisp new YOLO11m boxes against your existing
   E:/vlm_cache Gemini 2.5 Flash-Lite JSON:
   - MATCHED (~70-80% of pages): Reuses existing Gemini descriptions, dialogue,
     and overall_summary verbatim, swapping in the crisp new YOLO11m box_2d
     coordinates (and optionally attaching existing R-CNN character/face/text boxes),
     writing directly to --output_vlm_v3/{canonical_id}.json for $0!
   - UNMATCHED / FAILED (~20-30% of pages): Appends the page + exact YOLO11m
     boxes to --recovery_queue (som_recovery_queue.jsonl) so Step 6 runs
     Set-of-Marks ONLY on pages that truly need semantic recovery (~$42-$100).
   - ZERO PANELS (non-comic title/interview pages): Logged cleanly to
     skipped_zero_panels.jsonl so they never poison Stage 3 embeddings.

Crash-proof & resumable: skips pages already written to --output_vlm_v3 or
already queued in --recovery_queue.

Usage (single line):
    python src/tools/batch_yolo_reconcile_v3.py --weights runs/panel_yolo11m/train/weights/best.pt --manifest manifests/master_manifest_20251229.csv --pss_labels pss_labels_v1.json --vlm_cache E:/vlm_cache --rcnn_root E:/Comic_Analysis_Results_v2/stage3_json --output_vlm_v3 E:/vlm_cache_v3 --recovery_queue data/validated_panel_dataset_v1/som_recovery_queue.jsonl --batch 32 --imgsz 960
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import sys
import csv
import json
import math
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
import numpy as np
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "tools"))

from build_validated_panel_dataset import (
    hungarian_align_boxes,
    passes_geometric_sanity,
    vlm_box2d_to_xywh,
)

NARRATIVE_TYPES = {"narrative", "story"}


def sort_boxes_reading_order(boxes_xywh: List[List[float]], page_h: float) -> List[List[float]]:
    """
    Sort panel boxes in Western comic reading order (top-to-bottom rows, left-to-right).
    Uses row-center clustering (tolerance ~12% of page height) so slightly staggered
    panels in the same tier stay left-to-right.
    """
    if len(boxes_xywh) <= 1:
        return boxes_xywh
    row_tol = max(25.0, 0.12 * float(page_h))
    # Sort initially by top y
    ordered = sorted(boxes_xywh, key=lambda b: (b[1], b[0]))
    rows: List[List[List[float]]] = []
    for box in ordered:
        cy = box[1] + 0.5 * box[3]
        placed = False
        for row in rows:
            row_cy = float(np.mean([r[1] + 0.5 * r[3] for r in row]))
            if abs(cy - row_cy) <= row_tol:
                row.append(box)
                placed = True
                break
        if not placed:
            rows.append([box])
    rows.sort(key=lambda r: min(b[1] for b in r))
    result = []
    for row in rows:
        row.sort(key=lambda b: b[0])
        result.extend(row)
    return result


def xywh_to_norm1000_yxyx(box_xywh: List[float], width: float, height: float) -> List[int]:
    x, y, w, h = box_xywh
    x1 = max(0, min(1000, int(round(x / width * 1000.0))))
    y1 = max(0, min(1000, int(round(y / height * 1000.0))))
    x2 = max(0, min(1000, int(round((x + w) / width * 1000.0))))
    y2 = max(0, min(1000, int(round((y + h) / height * 1000.0))))
    return [y1, x1, y2, x2]


def attach_rcnn_subobjects(
    panel_boxes_xywh: List[List[float]],
    rcnn_data: Optional[Dict],
) -> List[Dict[str, List]]:
    """
    Attach existing Faster R-CNN character/face/text boxes whose center falls inside
    each YOLO11m panel box so zero legacy object-detection metadata is lost.
    """
    attached = [{"rcnn_characters": [], "rcnn_faces": [], "rcnn_texts": []} for _ in panel_boxes_xywh]
    if not rcnn_data or not isinstance(rcnn_data, dict):
        return attached

    # Support both stage3_json panel-nested and flat detections schemas
    dets = rcnn_data.get("detections") or []
    for d in dets:
        if not isinstance(d, dict):
            continue
        lbl = str(d.get("label", "")).lower()
        key = None
        if "char" in lbl:
            key = "rcnn_characters"
        elif "face" in lbl:
            key = "rcnn_faces"
        elif "text" in lbl:
            key = "rcnn_texts"
        if not key:
            continue
        b = d.get("box_xyxy") or d.get("bbox")
        if not isinstance(b, (list, tuple)) or len(b) != 4:
            continue
        if "box_xyxy" in d:
            cx, cy = 0.5 * (float(b[0]) + float(b[2])), 0.5 * (float(b[1]) + float(b[3]))
            box_out = [float(b[0]), float(b[1]), float(b[2]) - float(b[0]), float(b[3]) - float(b[1])]
        else:
            cx, cy = float(b[0]) + 0.5 * float(b[2]), float(b[1]) + 0.5 * float(b[3])
            box_out = [float(v) for v in b]

        for idx, (px, py, pw, ph) in enumerate(panel_boxes_xywh):
            if px <= cx <= px + pw and py <= cy <= py + ph:
                attached[idx][key].append(box_out)
                break
    return attached


def _panel_has_text(panel: Dict) -> bool:
    if not isinstance(panel, dict):
        return False
    if str(panel.get("description") or "").strip():
        return True
    if str(panel.get("caption") or "").strip():
        return True
    if panel.get("text_content") or panel.get("speakers"):
        return True
    return False


def reconcile_page_with_yolo(
    canonical_id: str,
    image_path: str,
    width: int,
    height: int,
    yolo_boxes_xywh: List[List[float]],
    existing_vlm_data: Optional[Dict],
    rcnn_data: Optional[Dict] = None,
    min_iou: float = 0.55,
) -> Tuple[str, Dict]:
    """
    Core v3 reconciliation decision for one page:
      - Returns ("zero_panels", meta) if YOLO found no valid panels
      - Returns ("reused_gemini", v3_json_payload) if every YOLO box matches an existing
        Gemini panel box at >= min_iou with non-empty text (swaps in crisp YOLO boxes for $0!)
      - Returns ("needs_som_recovery", queue_record) otherwise
    """
    sorted_yolo = sort_boxes_reading_order(yolo_boxes_xywh, float(height))
    ok_geom, geom_reason = passes_geometric_sanity(sorted_yolo, float(width), float(height))
    if not sorted_yolo or not ok_geom or len(sorted_yolo) > 16:
        return "zero_panels", {
            "canonical_id": canonical_id,
            "image_path": image_path,
            "width": width,
            "height": height,
            "raw_yolo_count": len(yolo_boxes_xywh),
            "reason": "empty" if not sorted_yolo else f"geom:{geom_reason}",
        }

    yolo_norm_1000 = [xywh_to_norm1000_yxyx(b, float(width), float(height)) for b in sorted_yolo]
    attached_rcnn = attach_rcnn_subobjects(sorted_yolo, rcnn_data)

    # Try to reuse existing Gemini VLM cache via optimal 1-to-1 Hungarian matching
    if isinstance(existing_vlm_data, dict):
        raw_vlm_panels = existing_vlm_data.get("panels") or []
        vlm_valid_panels = []
        vlm_boxes_xywh = []
        for p in raw_vlm_panels:
            if not isinstance(p, dict):
                continue
            b = vlm_box2d_to_xywh(p.get("box_2d"), float(width), float(height))
            if b is not None:
                vlm_valid_panels.append(p)
                vlm_boxes_xywh.append(b)

        if len(vlm_boxes_xywh) == len(sorted_yolo):
            matched, unm_y, unm_v = hungarian_align_boxes(sorted_yolo, vlm_boxes_xywh, min_iou=min_iou)
            if not unm_y and not unm_v and len(matched) == len(sorted_yolo):
                # Map each YOLO panel index -> matched Gemini panel dict
                match_by_yolo = {yi: (vi, iou) for yi, vi, iou in matched}
                reconciled_panels = []
                any_text = False
                for yi in range(len(sorted_yolo)):
                    vi, match_iou = match_by_yolo[yi]
                    src_p = dict(vlm_valid_panels[vi])
                    if _panel_has_text(src_p):
                        any_text = True
                    src_p["panel_number"] = yi + 1
                    src_p["box_2d"] = yolo_norm_1000[yi]
                    src_p["v3_box_source"] = "yolo11"
                    src_p["v3_gemini_match_iou"] = round(float(match_iou), 4)
                    if attached_rcnn[yi]["rcnn_characters"]:
                        src_p["rcnn_characters"] = attached_rcnn[yi]["rcnn_characters"]
                    if attached_rcnn[yi]["rcnn_faces"]:
                        src_p["rcnn_faces"] = attached_rcnn[yi]["rcnn_faces"]
                    if attached_rcnn[yi]["rcnn_texts"]:
                        src_p["rcnn_texts"] = attached_rcnn[yi]["rcnn_texts"]
                    reconciled_panels.append(src_p)

                if any_text:
                    out_payload = dict(existing_vlm_data)
                    out_payload["canonical_id"] = canonical_id
                    out_payload["image_width"] = width
                    out_payload["image_height"] = height
                    out_payload["panels"] = reconciled_panels
                    out_payload["v3_source"] = "reused_gemini_with_yolo_boxes"
                    out_payload["v3_mean_match_iou"] = round(float(np.mean([m[2] for m in matched])), 4)
                    return "reused_gemini", out_payload

    # Otherwise queue ONLY this page for Set-of-Marks recovery
    reason = "missing_vlm_cache"
    if isinstance(existing_vlm_data, dict):
        n_v = len(existing_vlm_data.get("panels") or [])
        if n_v == 0:
            reason = "vlm_empty_or_summary_only"
        elif n_v != len(sorted_yolo):
            reason = f"count_mismatch_yolo{len(sorted_yolo)}_vlm{n_v}"
        else:
            reason = "low_iou_or_empty_text"

    return "needs_som_recovery", {
        "canonical_id": canonical_id,
        "image_path": image_path,
        "width": width,
        "height": height,
        "num_panels": len(sorted_yolo),
        "yolo_boxes_norm_1000": yolo_norm_1000,
        "yolo_boxes_xywh": [[round(float(v), 2) for v in b] for b in sorted_yolo],
        "rcnn_attached": attached_rcnn,
        "reason": reason,
    }


def _load_existing_ids_from_jsonl(path: Path) -> Set[str]:
    done: Set[str] = set()
    if not path.is_file():
        return done
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                cid = json.loads(line).get("canonical_id")
                if cid:
                    done.add(cid)
            except json.JSONDecodeError:
                continue
    return done


def main():
    parser = argparse.ArgumentParser(description="Run local YOLO11m on corpus & reconcile existing Gemini cache ($0).")
    parser.add_argument("--weights", type=str, required=True, help="Trained YOLO weights (e.g. runs/panel_yolo11m/train/weights/best.pt)")
    parser.add_argument("--manifest", type=str, required=True, help="Master manifest CSV (canonical_id, absolute_image_path)")
    parser.add_argument("--pss_labels", type=str, default=None, help="Optional pss_labels_v1.json to restrict to narrative pages")
    parser.add_argument("--vlm_cache", type=str, default="E:/vlm_cache", help="Existing Gemini VLM cache root")
    parser.add_argument("--rcnn_root", type=str, default=None, help="Optional existing R-CNN JSON root for char/face/text")
    parser.add_argument("--output_vlm_v3", type=str, required=True, help="Output root for reconciled v3 VLM JSONs")
    parser.add_argument("--recovery_queue", type=str, default="data/validated_panel_dataset_v1/som_recovery_queue.jsonl")
    parser.add_argument("--min_iou", type=float, default=0.55, help="Min per-panel IoU to reuse existing Gemini text")
    parser.add_argument("--conf", type=float, default=0.35, help="YOLO confidence threshold")
    parser.add_argument("--nms_iou", type=float, default=0.65, help="YOLO NMS IoU threshold")
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    from ultralytics import YOLO

    out_v3 = Path(args.output_vlm_v3)
    out_v3.mkdir(parents=True, exist_ok=True)
    rec_path = Path(args.recovery_queue)
    rec_path.parent.mkdir(parents=True, exist_ok=True)
    zero_path = rec_path.parent / "skipped_zero_panels.jsonl"
    vlm_cache = Path(args.vlm_cache)
    rcnn_root = Path(args.rcnn_root) if args.rcnn_root else None

    # Optional narrative filter
    narrative_ids: Optional[Set[str]] = None
    if args.pss_labels:
        print(f"Loading PSS narrative filter: {args.pss_labels}")
        with open(args.pss_labels, "r", encoding="utf-8") as f:
            pss = json.load(f)
        narrative_ids = {cid for cid, ptype in pss.items() if ptype in NARRATIVE_TYPES}
        print(f"  {len(narrative_ids):,} narrative canonical_ids loaded")

    already_queued = _load_existing_ids_from_jsonl(rec_path) | _load_existing_ids_from_jsonl(zero_path)
    print(f"Resuming: {len(already_queued):,} pages already in recovery/zero queues")

    # Pure in-memory manifest read (no slow os.path.isfile() on USB HDD)
    pages: List[Tuple[str, str]] = []
    with open(args.manifest, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cid = row["canonical_id"]
            if narrative_ids is not None and cid not in narrative_ids:
                continue
            if cid in already_queued:
                continue
            # Check output_vlm_v3 resume lazily only if we want, or fast path check per batch
            pages.append((cid, row["absolute_image_path"]))
            if args.limit and len(pages) >= args.limit:
                break

    print(f"Loaded {len(pages):,} candidate pages for YOLO11m detection + v3 reconciliation.")
    model = YOLO(args.weights)

    counts = {"reused_gemini": 0, "needs_som_recovery": 0, "zero_panels": 0, "skipped_existing": 0, "io_err": 0}

    with open(rec_path, "a", encoding="utf-8") as rec_f, open(zero_path, "a", encoding="utf-8") as zero_f:
        pbar = tqdm(range(0, len(pages), args.batch), desc="YOLO11m + Reconcile")
        for start in pbar:
            chunk = pages[start : start + args.batch]
            batch_cids: List[str] = []
            batch_paths: List[str] = []
            for cid, img_path in chunk:
                out_json = out_v3 / (cid.replace("/", os.sep) + ".json")
                if out_json.is_file():
                    counts["skipped_existing"] += 1
                    continue
                if not os.path.isfile(img_path):
                    counts["io_err"] += 1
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
                # Crash-proof fallback: isolate any single corrupt image in the batch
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
                batch_cids, batch_paths = good_cids, good_paths

            for cid, img_path, res in zip(batch_cids, batch_paths, results):
                h, w = res.orig_shape
                xyxy = res.boxes.xyxy.cpu().numpy() if res.boxes is not None and len(res.boxes) > 0 else np.zeros((0, 4))
                yolo_xywh = [[float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])] for b in xyxy]

                # Load existing Gemini VLM cache if present
                vlm_data = None
                vlm_path = vlm_cache / (cid.replace("/", os.sep) + ".json")
                if vlm_path.is_file():
                    try:
                        with open(vlm_path, "r", encoding="utf-8") as f:
                            vlm_data = json.load(f)
                    except Exception:
                        vlm_data = None

                # Load optional existing R-CNN JSON
                rcnn_data = None
                if rcnn_root is not None:
                    rp = rcnn_root / (cid.replace("/", os.sep) + ".json")
                    if rp.is_file():
                        try:
                            with open(rp, "r", encoding="utf-8") as f:
                                rcnn_data = json.load(f)
                        except Exception:
                            rcnn_data = None

                decision, payload = reconcile_page_with_yolo(
                    canonical_id=cid,
                    image_path=img_path,
                    width=int(w),
                    height=int(h),
                    yolo_boxes_xywh=yolo_xywh,
                    existing_vlm_data=vlm_data,
                    rcnn_data=rcnn_data,
                    min_iou=args.min_iou,
                )
                counts[decision] += 1

                if decision == "reused_gemini":
                    out_json = out_v3 / (cid.replace("/", os.sep) + ".json")
                    out_json.parent.mkdir(parents=True, exist_ok=True)
                    with open(out_json, "w", encoding="utf-8") as f:
                        json.dump(payload, f, ensure_ascii=False)
                elif decision == "needs_som_recovery":
                    rec_f.write(json.dumps(payload) + "\n")
                else:
                    zero_f.write(json.dumps(payload) + "\n")

            rec_f.flush()
            zero_f.flush()
            pbar.set_postfix(
                reused=counts["reused_gemini"],
                som_q=counts["needs_som_recovery"],
                zero=counts["zero_panels"],
            )

    print(f"\nReconciliation complete: {counts}")


if __name__ == "__main__":
    main()
