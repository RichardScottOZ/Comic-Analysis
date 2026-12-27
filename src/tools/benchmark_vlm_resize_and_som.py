#!/usr/bin/env python3
"""
P0 Benchmark Tool: VLM Image-Resize Boxes-Only Teacher & Set-of-Marks (SoM) Semantics

Empirically measures:
1. boxes_resize mode: How pre-resizing high-res comic scans (e.g. max_side=768/1024/1280)
   + compact boxes-only JSON + reasoning effort affects visual tokens, cost/50K pages,
   and Hungarian-matched IoU against reference full-res boxes.
2. som_text mode: Draws numbered red boxes (1..N) onto a resized page and benchmarks
   full descriptions + dialogue + page summary on low-cost VLMs (e.g. gemma-4-26b-a4b-it,
   qwen4-35b-a3b, gemini-2.5-flash-lite) so the VLM never wastes tokens or fails on boxes.

Usage:
    # 1) Test Qwen4 boxes-only resize sweep on a single page or manifest of 20 hard pages
    python src/tools/benchmark_vlm_resize_and_som.py \
        --mode boxes_resize \
        --images "E:/amazon/Low 024/Low 024 - p002.jpg" \
        --ref_json "local_test_output/single_page_integrated/Low 024 - p002_qwen_qwen4-35b-a3b_grounded.json" \
        --models "qwen/qwen4-35b-a3b" \
        --max_sides 768 1024 1280 \
        --reasoning_effort none

    # 2) Test Set-of-Marks full descriptions + dialogue using known boxes
    python src/tools/benchmark_vlm_resize_and_som.py \
        --mode som_text \
        --images "E:/amazon/Low 024/Low 024 - p002.jpg" \
        --ref_json "local_test_output/single_page_integrated/Low 024 - p002_qwen_qwen4-35b-a3b_grounded.json" \
        --models "google/gemma-4-26b-a4b-it" "qwen/qwen4-35b-a3b" "google/gemini-2.5-flash-lite" \
        --max_sides 1024
"""

import os
import sys
import csv
import json
import time
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "version2"))
from batch_comic_analysis_vlm import analyze_comic_page


def box_iou_yxyx(a: List[float], b: List[float]) -> float:
    """IoU for [ymin, xmin, ymax, xmax] boxes in 0-1000 space."""
    ay1, ax1, ay2, ax2 = a
    by1, bx1, by2, bx2 = b
    iy1, ix1 = max(ay1, by1), max(ax1, bx1)
    iy2, ix2 = min(ay2, by2), min(ax2, bx2)
    inter = max(0.0, iy2 - iy1) * max(0.0, ix2 - ix1)
    area_a = max(0.0, ay2 - ay1) * max(0.0, ax2 - ax1)
    area_b = max(0.0, by2 - by1) * max(0.0, bx2 - bx1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def hungarian_box_metrics(pred_boxes: List[List[float]], ref_boxes: List[List[float]]) -> Dict[str, float]:
    """Compute optimal 1-to-1 Hungarian matching IoU and exact-count match vs reference."""
    n_pred, n_ref = len(pred_boxes), len(ref_boxes)
    if n_pred == 0 and n_ref == 0:
        return {"mean_matched_iou": 1.0, "min_matched_iou": 1.0, "recall_50": 1.0, "precision_50": 1.0, "exact_count": 1.0}
    if n_pred == 0 or n_ref == 0:
        return {"mean_matched_iou": 0.0, "min_matched_iou": 0.0, "recall_50": 0.0, "precision_50": 0.0, "exact_count": 0.0}

    iou_mat = np.zeros((n_pred, n_ref), dtype=np.float64)
    for i, pb in enumerate(pred_boxes):
        for j, rb in enumerate(ref_boxes):
            iou_mat[i, j] = box_iou_yxyx(pb, rb)

    row_ind, col_ind = linear_sum_assignment(-iou_mat)
    matched_ious = [float(iou_mat[r, c]) for r, c in zip(row_ind, col_ind)]
    tp50 = sum(1 for v in matched_ious if v >= 0.5)
    return {
        "mean_matched_iou": float(np.mean(matched_ious)) if matched_ious else 0.0,
        "min_matched_iou": float(np.min(matched_ious)) if matched_ious else 0.0,
        "precision_50": tp50 / n_pred,
        "recall_50": tp50 / n_ref,
        "exact_count": 1.0 if n_pred == n_ref else 0.0,
    }


def extract_valid_boxes(payload) -> List[List[float]]:
    if isinstance(payload, dict) and "response" in payload and "panels" not in payload:
        payload = payload["response"]
    if isinstance(payload, list):
        panels = payload
    elif isinstance(payload, dict):
        panels = payload.get("panels") or []
    else:
        panels = []
    boxes = []
    for p in panels:
        if not isinstance(p, dict):
            continue
        b = p.get("box_2d")
        if isinstance(b, (list, tuple)) and len(b) == 4 and all(v is not None for v in b):
            try:
                y1, x1, y2, x2 = [float(v) for v in b]
                if y2 > y1 and x2 > x1:
                    boxes.append([y1, x1, y2, x2])
            except (TypeError, ValueError):
                pass
    return boxes


def save_box_overlay(image_path: Path, boxes: List[List[float]], out_path: Path):
    """Save a quick visual check of predicted [ymin, xmin, ymax, xmax] 0-1000 boxes."""
    if not boxes:
        return
    with Image.open(image_path) as img:
        img = img.convert("RGB")
        w, h = img.size
        draw = ImageDraw.Draw(img)
        for idx, (y1, x1, y2, x2) in enumerate(boxes, start=1):
            px1, py1 = int(x1 / 1000.0 * w), int(y1 / 1000.0 * h)
            px2, py2 = int(x2 / 1000.0 * w), int(y2 / 1000.0 * h)
            draw.rectangle([px1, py1, px2, py2], outline=(0, 110, 255), width=5)
            draw.text((px1 + 8, py1 + 8), f"P{idx}", fill=(255, 255, 0))
        img.save(out_path, quality=85)


def load_image_list(
    images: Optional[List[str]],
    folder: Optional[str],
    manifest_csv: Optional[str],
    limit: Optional[int],
) -> List[Path]:
    paths: List[Path] = []
    if images:
        paths.extend(Path(p) for p in images)
    if folder:
        fdir = Path(folder)
        imgs = sorted(
            p for p in fdir.iterdir()
            if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")
        )
        paths.extend(imgs)
    if manifest_csv:
        with open(manifest_csv, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                p = row.get("absolute_image_path") or row.get("image_path")
                if p:
                    paths.append(Path(p))
    if limit:
        paths = paths[:limit]
    return paths


def main():
    parser = argparse.ArgumentParser(description="Benchmark VLM pre-resizing (boxes-only / integrated) and Set-of-Marks semantics.")
    parser.add_argument("--mode", choices=["boxes_resize", "integrated_resize", "som_text"], required=True)
    parser.add_argument("--images", nargs="*", help="One or more image paths")
    parser.add_argument("--folder", type=str, default=None, help="Folder of comic page images (e.g. 'E:/amazon/#Guardian 001')")
    parser.add_argument("--manifest_csv", type=str, default=None, help="Optional CSV with absolute_image_path column")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--ref_json", type=str, default=None, help="Reference VLM JSON with box_2d (for IoU or SoM boxes)")
    parser.add_argument("--models", nargs="+", default=["qwen/qwen4-35b-a3b"])
    parser.add_argument("--max_sides", nargs="+", type=int, default=[768, 1024, 1280])
    parser.add_argument("--jpeg_quality", type=int, default=85)
    parser.add_argument("--reasoning_effort", type=str, default=None, help="e.g. none, minimal, low")
    parser.add_argument("--max_tokens", type=int, default=None)
    parser.add_argument("--workers", type=int, default=1, help="Concurrent API workers (e.g. 4 for a full issue)")
    parser.add_argument("--api_key", type=str, default=os.environ.get("OPENROUTER_API_KEY"))
    parser.add_argument("--output_dir", type=str, default="local_test_output/p0_resize_som_benchmark")
    args = parser.parse_args()

    if not args.api_key:
        parser.error("Provide --api_key or set OPENROUTER_API_KEY")

    image_paths = load_image_list(args.images, args.folder, args.manifest_csv, args.limit)
    if not image_paths:
        parser.error("No images provided via --images, --folder, or --manifest_csv")

    ref_boxes: Optional[List[List[float]]] = None
    if args.ref_json:
        with open(args.ref_json, "r", encoding="utf-8") as f:
            ref_boxes = extract_valid_boxes(json.load(f))
        print(f"Loaded {len(ref_boxes)} reference boxes from {args.ref_json}")

    if args.mode == "som_text" and not ref_boxes:
        parser.error("--mode som_text requires --ref_json with valid box_2d coordinates")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.max_tokens:
        max_tokens = args.max_tokens
    elif args.mode == "boxes_resize":
        max_tokens = 2048
    else:
        max_tokens = 6144

    jobs = [(img_path, model, max_side) for img_path in image_paths for model in args.models for max_side in args.max_sides]

    def _run_one(job):
        img_path, model, max_side = job
        t0 = time.time()
        res = analyze_comic_page(
            image_path=str(img_path),
            model=model,
            api_key=args.api_key,
            max_tokens=max_tokens,
            max_side=max_side,
            jpeg_quality=args.jpeg_quality,
            include_grounding=(args.mode == "integrated_resize"),
            boxes_only=(args.mode == "boxes_resize"),
            som_boxes_norm_1000=ref_boxes if args.mode == "som_text" else None,
            reasoning_effort=args.reasoning_effort,
        )
        elapsed = time.time() - t0
        usage = res.get("usage") or {}
        content = res.get("content") if res.get("status") == "success" else {}
        pred_boxes = extract_valid_boxes(content)
        if isinstance(content, list):
            panels_out = content
        elif isinstance(content, dict):
            panels_out = content.get("panels", [])
        else:
            panels_out = []

        metrics = hungarian_box_metrics(pred_boxes, ref_boxes) if (args.mode in ("boxes_resize", "integrated_resize") and ref_boxes) else {}
        row = {
            "image": img_path.name,
            "mode": args.mode,
            "model": model,
            "max_side": max_side,
            "reasoning_effort": args.reasoning_effort or "default",
            "status": res.get("status"),
            "latency_s": round(elapsed, 2),
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
            "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0),
            "cost_usd": usage.get("cost", 0.0),
            "cost_per_50k_usd": round(usage.get("cost", 0.0) * 50_000, 2),
            "cost_per_200k_usd": round(usage.get("cost", 0.0) * 200_000, 2),
            "n_panels": len(panels_out),
            "n_boxes": len(pred_boxes),
            "mean_matched_iou": round(metrics.get("mean_matched_iou", -1.0), 4) if metrics else "",
            "exact_count": metrics.get("exact_count", ""),
        }
        safe_name = f"{img_path.stem}_{model.replace('/', '_')}_{args.mode}_{max_side}_{args.reasoning_effort or 'default'}.json"
        with open(out_dir / safe_name, "w", encoding="utf-8") as f:
            json.dump({"meta": row, "response": content, "usage": usage}, f, indent=2, ensure_ascii=False)
        if args.mode in ("boxes_resize", "integrated_resize") and pred_boxes:
            save_box_overlay(img_path, pred_boxes, out_dir / safe_name.replace(".json", "_boxes.jpg"))
        return row

    records = []
    if args.workers > 1 and len(jobs) > 1:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_run_one, j) for j in jobs]
            for fut in as_completed(futs):
                row = fut.result()
                records.append(row)
                print(
                    f"[{row['mode']}] {row['image']} | {row['model']} max_side={row['max_side']} | "
                    f"status={row['status']} in={row['prompt_tokens']} out={row['completion_tokens']} "
                    f"(reas={row['reasoning_tokens']}) cost=${row['cost_usd']:.6f} panels={row['n_panels']} boxes={row['n_boxes']}"
                )
        records.sort(key=lambda r: (r["image"], r["model"], r["max_side"]))
    else:
        for j in jobs:
            row = _run_one(j)
            records.append(row)
            print(
                f"[{row['mode']}] {row['image']} | {row['model']} max_side={row['max_side']} | "
                f"status={row['status']} in={row['prompt_tokens']} out={row['completion_tokens']} "
                f"(reas={row['reasoning_tokens']}) cost=${row['cost_usd']:.6f} ($/50K=${row['cost_per_50k_usd']:.2f}) "
                f"panels={row['n_panels']} boxes={row['n_boxes']} iou={row['mean_matched_iou']}"
            )

    csv_path = out_dir / f"summary_{args.mode}.csv"
    if records:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
            writer.writeheader()
            writer.writerows(records)
        tot_cost = sum(r["cost_usd"] for r in records)
        avg_in = np.mean([r["prompt_tokens"] for r in records])
        avg_out = np.mean([r["completion_tokens"] for r in records])
        ok = sum(1 for r in records if r["status"] == "success")
        print(
            f"\nSaved summary table: {csv_path}\n"
            f"  Pages succeeded : {ok}/{len(records)}\n"
            f"  Avg tokens      : in={avg_in:.0f}, out={avg_out:.0f}\n"
            f"  Total cost      : ${tot_cost:.5f} (avg ${tot_cost/len(records):.6f}/page -> "
            f"${tot_cost/len(records)*50_000:.2f}/50K, ${tot_cost/len(records)*1_000_000:.0f}/1M)"
        )


if __name__ == "__main__":
    main()
