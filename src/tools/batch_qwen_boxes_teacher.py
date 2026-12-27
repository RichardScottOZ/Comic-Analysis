#!/usr/bin/env python3
"""
Resumable Batch Boxes-Only VLM Teacher (P3)

Runs pre-resized boxes-only `qwen/qwen4-35b-a3b` (max_side=1024, reasoning_effort=low,
~$0.00015/page -> ~$5.25 for 35K hard pages) over `hard_teacher_queue.csv` (or
`gold_eval_candidates.csv` to pre-label your 800-page Gold Eval set for ~$0.12!).

Features:
- Crash-proof incremental JSONL persistence (resume skips already-completed canonical_ids)
- Built-in hard spend cap (--max_cost_usd) + exponential backoff retry
- Automatic geometric sanity filtering (degenerate/duplicate/extreme-aspect boxes rejected)
- Direct export to COCO JSON + YOLO Parquet (same schema as silver_consensus_train.parquet)
- Optional --merge_silver_parquet / --merge_silver_coco to produce a combined training set
  ready to plug straight into `src/tools/train_panel_detector.py`

Usage:
    # 1) Pre-label your 800-page Gold Eval set (~$0.12 total)
    python src/tools/batch_qwen_boxes_teacher.py \
        --queue_csv data/validated_panel_dataset_v1/gold_eval_candidates.csv \
        --manifest manifests/master_manifest_20251229.csv \
        --output_dir data/validated_panel_dataset_v1/gold_prelabels \
        --workers 6 --max_cost_usd 0.50

    # 2) Label 35K hard pages from hard_teacher_queue.csv (~$5.25 total) & merge with Silver
    python src/tools/batch_qwen_boxes_teacher.py \
        --queue_csv data/validated_panel_dataset_v1/hard_teacher_queue.csv \
        --manifest manifests/master_manifest_20251229.csv \
        --output_dir data/validated_panel_dataset_v1/hard_teacher_qwen4 \
        --workers 8 --max_cost_usd 8.00 \
        --merge_silver_parquet data/validated_panel_dataset_v1/silver_consensus_train.parquet
"""

import os
import sys
import csv
import json
import time
import threading
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "version2"))
sys.path.insert(0, str(ROOT / "src" / "tools"))

from batch_comic_analysis_vlm import analyze_comic_page
from build_validated_panel_dataset import (
    extract_series_id,
    passes_geometric_sanity,
    vlm_box2d_to_xywh,
)


def _normalize_key(cid: str) -> str:
    for prefix in (
        "CalibreComics_extracted/",
        "CalibreComics_extracted_20251107/",
        "CalibreComics_extracted\\",
        "amazon/",
    ):
        if cid.startswith(prefix):
            cid = cid[len(prefix):]
    cid = cid.lower()
    for ext in (".jpg.png", ".png", ".jpg", ".jpeg", ".webp"):
        if cid.endswith(ext):
            cid = cid[: -len(ext)]
            break
    return cid.replace("/", "_").replace("\\", "_").strip()


def load_manifest_lookup(manifest_csv: str) -> Tuple[Dict[str, str], Dict[str, str]]:
    exact: Dict[str, str] = {}
    norm: Dict[str, str] = {}
    with open(manifest_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cid = row["canonical_id"]
            path = row["absolute_image_path"]
            exact[cid] = path
            norm[_normalize_key(cid)] = path
    return exact, norm


def resolve_image_path(cid: str, rcnn_cid: str, exact: Dict[str, str], norm: Dict[str, str]) -> Optional[str]:
    for key in (cid, rcnn_cid):
        if not key or key == "NOT_FOUND":
            continue
        if key in exact:
            return exact[key]
        nk = _normalize_key(key)
        if nk in norm:
            return norm[nk]
    return None


def parse_boxes_from_response(content, width: int, height: int) -> List[List[float]]:
    """Extract valid pixel-space [x, y, w, h] boxes from boxes-only VLM response."""
    if isinstance(content, dict) and "response" in content and "panels" not in content:
        content = content["response"]
    if isinstance(content, list):
        panels = content
    elif isinstance(content, dict):
        panels = content.get("panels") or []
    else:
        panels = []

    boxes_xywh: List[List[float]] = []
    for p in panels:
        if not isinstance(p, dict):
            continue
        b = vlm_box2d_to_xywh(p.get("box_2d"), float(width), float(height))
        if b is not None:
            boxes_xywh.append(b)
    # Sort in rough top-to-bottom, left-to-right reading order
    boxes_xywh.sort(key=lambda b: (round(b[1] / 50.0), b[0]))
    return boxes_xywh


def load_completed_jsonl(jsonl_path: Path) -> Dict[str, Dict]:
    completed: Dict[str, Dict] = {}
    if not jsonl_path.is_file():
        return completed
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                cid = rec.get("canonical_id")
                if cid:
                    completed[cid] = rec
            except json.JSONDecodeError:
                continue
    return completed


def export_teacher_records(
    jsonl_path: Path,
    out_dir: Path,
    merge_silver_parquet: Optional[str] = None,
) -> Dict[str, int]:
    """
    Validate all records in teacher_results.jsonl with geometric sanity checks
    and export COCO JSON + YOLO Parquet (plus optional merged Silver+Teacher train files).
    """
    completed = load_completed_jsonl(jsonl_path)
    coco = {
        "images": [],
        "annotations": [],
        "categories": [{"id": 1, "name": "panel"}],
    }
    yolo_rows = []
    ann_id = 1
    img_id = 1
    kept = 0
    rejected = 0

    for cid, rec in completed.items():
        if rec.get("status") != "success":
            rejected += 1
            continue
        boxes = rec.get("boxes_xywh") or []
        w, h = int(rec.get("width", 0)), int(rec.get("height", 0))
        ok, _ = passes_geometric_sanity(boxes, float(w), float(h))
        if not ok or len(boxes) > 16:
            rejected += 1
            continue

        kept += 1
        coco["images"].append({
            "id": img_id,
            "file_name": rec["image_path"],
            "canonical_id": cid,
            "width": w,
            "height": h,
        })
        yolo_lines = []
        for x, y, bw, bh in boxes:
            coco["annotations"].append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": 1,
                "bbox": [round(float(x), 2), round(float(y), 2), round(float(bw), 2), round(float(bh), 2)],
                "area": round(float(bw * bh), 2),
                "iscrowd": 0,
            })
            ann_id += 1
            cx = max(0.0, min(1.0, (x + 0.5 * bw) / w))
            cy = max(0.0, min(1.0, (y + 0.5 * bh) / h))
            nw = max(0.0, min(1.0, bw / w))
            nh = max(0.0, min(1.0, bh / h))
            yolo_lines.append(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

        yolo_rows.append({
            "canonical_id": cid,
            "series_id": rec.get("series_id") or extract_series_id(cid),
            "image_path": rec["image_path"],
            "width": w,
            "height": h,
            "num_panels": len(boxes),
            "min_iou": 1.0,
            "mean_iou": 1.0,
            "yolo_labels": "\n".join(yolo_lines),
            "source": f"teacher:{rec.get('model', 'qwen4')}",
        })
        img_id += 1

    with open(out_dir / "teacher_boxes_coco.json", "w", encoding="utf-8") as f:
        json.dump(coco, f)
    teacher_df = pd.DataFrame(yolo_rows)
    teacher_df.to_parquet(out_dir / "teacher_boxes.parquet", index=False)

    stats = {"total_jsonl": len(completed), "kept": kept, "rejected": rejected}

    if merge_silver_parquet and Path(merge_silver_parquet).is_file():
        silver_df = pd.read_parquet(merge_silver_parquet)
        if "source" not in silver_df.columns:
            silver_df["source"] = "silver_consensus"
        # Deduplicate by canonical_id (prefer teacher on hard pages if overlap exists)
        merged = pd.concat([silver_df, teacher_df], ignore_index=True)
        merged = merged.drop_duplicates(subset=["canonical_id"], keep="last").reset_index(drop=True)
        merged.to_parquet(out_dir / "combined_train.parquet", index=False)
        stats["merged_train_rows"] = len(merged)

    return stats


def main():
    parser = argparse.ArgumentParser(description="Resumable batch Qwen4 boxes-only teacher labeling.")
    parser.add_argument("--queue_csv", type=str, required=True, help="hard_teacher_queue.csv or gold_eval_candidates.csv")
    parser.add_argument("--manifest", type=str, required=True, help="Master manifest CSV (canonical_id, absolute_image_path)")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--model", type=str, default="qwen/qwen4-35b-a3b")
    parser.add_argument("--max_side", type=int, default=1024)
    parser.add_argument("--jpeg_quality", type=int, default=85)
    parser.add_argument("--reasoning_effort", type=str, default="low")
    parser.add_argument("--max_tokens", type=int, default=2048)
    parser.add_argument("--timeout", type=int, default=90)
    parser.add_argument("--max_retries", type=int, default=3)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max_cost_usd", type=float, default=10.0, help="Hard spend guard in USD")
    parser.add_argument("--api_key", type=str, default=os.environ.get("OPENROUTER_API_KEY"))
    parser.add_argument("--merge_silver_parquet", type=str, default=None, help="Optional Silver train parquet to merge")
    parser.add_argument("--export_only", action="store_true", help="Skip API calls and only export/merge existing JSONL")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "teacher_results.jsonl"

    if args.export_only:
        stats = export_teacher_records(jsonl_path, out_dir, args.merge_silver_parquet)
        print(f"Export complete: {stats}")
        return

    if not args.api_key:
        parser.error("Provide --api_key or set OPENROUTER_API_KEY")

    completed = load_completed_jsonl(jsonl_path)
    already_spent = sum(float(r.get("cost_usd", 0.0)) for r in completed.values())
    print(f"Resuming: {len(completed):,} pages already in {jsonl_path} (${already_spent:.4f} spent so far)")

    print(f"Loading manifest lookup: {args.manifest} ...")
    exact_map, norm_map = load_manifest_lookup(args.manifest)
    print(f"  Loaded {len(exact_map):,} manifest entries. Resolving queue...")
    qdf = pd.read_csv(args.queue_csv)
    cid_col = "vlm_canonical_id" if "vlm_canonical_id" in qdf.columns else "canonical_id"
    rcnn_col = "rcnn_canonical_id" if "rcnn_canonical_id" in qdf.columns else cid_col

    pending: List[Tuple[str, str, str]] = []
    missing_paths = 0
    for row in qdf.itertuples(index=False):
        cid = str(getattr(row, cid_col))
        if cid in completed:
            continue
        rcid = str(getattr(row, rcnn_col, ""))
        # Pure in-memory lookup (no slow per-file os.path.isfile() on USB HDD);
        # _process_one handles any genuinely missing file lazily.
        img_path = resolve_image_path(cid, rcid, exact_map, norm_map)
        if not img_path:
            missing_paths += 1
            continue
        series_id = str(getattr(row, "series_id", "")) or extract_series_id(cid)
        pending.append((cid, img_path, series_id))
        if args.limit and len(pending) >= args.limit:
            break

    print(f"Pending pages: {len(pending):,} (skipped {missing_paths:,} unresolved manifest paths)")
    if not pending:
        stats = export_teacher_records(jsonl_path, out_dir, args.merge_silver_parquet)
        print(f"Nothing pending. Exported: {stats}")
        return

    write_lock = threading.Lock()
    stop_event = threading.Event()
    spend_state = {"total_usd": already_spent, "ok": 0, "err": 0}

    def _process_one(item: Tuple[str, str, str]) -> Optional[Dict]:
        if stop_event.is_set():
            return None
        cid, img_path, series_id = item
        try:
            with Image.open(img_path) as im:
                w, h = im.size
        except Exception as e:
            return {"canonical_id": cid, "series_id": series_id, "image_path": img_path, "status": "image_error", "error": str(e)}

        last_res = {}
        for attempt in range(args.max_retries):
            if stop_event.is_set():
                return None
            last_res = analyze_comic_page(
                image_path=img_path,
                model=args.model,
                api_key=args.api_key,
                timeout=args.timeout,
                max_tokens=args.max_tokens,
                max_side=args.max_side,
                jpeg_quality=args.jpeg_quality,
                boxes_only=True,
                reasoning_effort=args.reasoning_effort,
            )
            if last_res.get("status") == "success":
                break
            time.sleep(min(2.0 * (2 ** attempt), 20.0))

        usage = last_res.get("usage") or {}
        cost = float(usage.get("cost", 0.0))
        boxes_xywh = parse_boxes_from_response(last_res.get("content"), w, h) if last_res.get("status") == "success" else []
        ok_geom, geom_reason = passes_geometric_sanity(boxes_xywh, float(w), float(h)) if boxes_xywh else (False, "empty")

        return {
            "canonical_id": cid,
            "series_id": series_id,
            "image_path": img_path,
            "width": w,
            "height": h,
            "model": args.model,
            "max_side": args.max_side,
            "status": last_res.get("status", "error"),
            "error": last_res.get("error"),
            "geom_ok": ok_geom,
            "geom_reason": geom_reason,
            "num_panels": len(boxes_xywh),
            "boxes_xywh": boxes_xywh,
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
            "cost_usd": cost,
        }

    with open(jsonl_path, "a", encoding="utf-8") as jf:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_process_one, it) for it in pending]
            pbar = tqdm(as_completed(futs), total=len(futs), desc="Qwen4 teacher")
            for fut in pbar:
                rec = fut.result()
                if rec is None:
                    continue
                with write_lock:
                    jf.write(json.dumps(rec) + "\n")
                    jf.flush()
                    spend_state["total_usd"] += float(rec.get("cost_usd", 0.0))
                    if rec.get("status") == "success" and rec.get("geom_ok"):
                        spend_state["ok"] += 1
                    else:
                        spend_state["err"] += 1
                    pbar.set_postfix(
                        ok=spend_state["ok"],
                        err=spend_state["err"],
                        spent=f"${spend_state['total_usd']:.3f}",
                    )
                    if spend_state["total_usd"] >= args.max_cost_usd:
                        print(f"\n[BUDGET CAP] Reached ${spend_state['total_usd']:.4f} >= --max_cost_usd ${args.max_cost_usd:.2f}. Stopping cleanly.")
                        stop_event.set()

    stats = export_teacher_records(jsonl_path, out_dir, args.merge_silver_parquet)
    print(f"\nTeacher batch finished (${spend_state['total_usd']:.4f} total). Export summary: {stats}")


if __name__ == "__main__":
    main()
