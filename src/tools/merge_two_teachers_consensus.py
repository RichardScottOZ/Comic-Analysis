#!/usr/bin/env python3
"""
V3 Two-Teacher Consensus Merger (Inkling-2-Mini + Qwen4-35B-A3B)

Cross-checks two independent open-weight VLM teachers (e.g. thinkingmachines/inkling-2-mini
and qwen/qwen4-35b-a3b) on hard_teacher_queue.csv using optimal 1-to-1 Hungarian matching,
keeps ONLY pages where both agree on panel count AND every box meets --min_iou (default 0.85),
validates geometric sanity, and merges with silver_consensus_train.parquet into:
  - combined_train.parquet      (ready for train_panel_detector.py --arch yolo)
  - combined_train_coco.json    (ready for train_panel_detector.py --arch fasterrcnn_v2)
  - teacher_disagreements.csv   (pages where Inkling & Qwen4 disagreed, optional Glimmer 1.5 tie-break)

Usage (single line):
    python src/tools/merge_two_teachers_consensus.py --teacher_a data/validated_panel_dataset_v1/hard_teacher_inkling/teacher_results.jsonl --teacher_b data/validated_panel_dataset_v1/hard_teacher_qwen4/teacher_results.jsonl --silver_parquet data/validated_panel_dataset_v1/silver_consensus_train.parquet --output_dir data/validated_panel_dataset_v1 --min_iou 0.85
"""

import json
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "tools"))

from build_validated_panel_dataset import (
    extract_series_id,
    hungarian_align_boxes,
    passes_geometric_sanity,
)
from batch_qwen_boxes_teacher import load_completed_jsonl


def merge_two_teachers(
    jsonl_a: Path,
    jsonl_b: Path,
    out_dir: Path,
    silver_parquet: Optional[Path] = None,
    min_iou: float = 0.85,
    prefer: str = "a",
) -> Dict[str, int]:
    """
    Keep pages where Teacher A and Teacher B agree on exact count and all matched boxes >= min_iou.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    recs_a = load_completed_jsonl(jsonl_a)
    recs_b = load_completed_jsonl(jsonl_b)
    common_cids = sorted(set(recs_a.keys()) & set(recs_b.keys()))

    agreed_rows: List[Dict] = []
    disagree_rows: List[Dict] = []
    coco = {
        "images": [],
        "annotations": [],
        "categories": [{"id": 1, "name": "panel"}],
    }
    ann_id = 1
    img_id = 1

    for cid in common_cids:
        ra, rb = recs_a[cid], recs_b[cid]
        if ra.get("status") != "success" or rb.get("status") != "success":
            disagree_rows.append({"canonical_id": cid, "reason": "api_error", "n_a": ra.get("num_panels", 0), "n_b": rb.get("num_panels", 0), "min_iou": 0.0})
            continue

        ba = ra.get("boxes_xywh") or []
        bb = rb.get("boxes_xywh") or []
        w, h = int(ra.get("width", 0)), int(ra.get("height", 0))

        # Both agreeing on 0 panels (e.g. non-comic author interview page) -> skip for panel training
        if len(ba) == 0 and len(bb) == 0:
            continue

        if len(ba) != len(bb) or len(ba) > 16:
            disagree_rows.append({"canonical_id": cid, "reason": "count_mismatch", "n_a": len(ba), "n_b": len(bb), "min_iou": 0.0})
            continue

        matched, unm_a, unm_b = hungarian_align_boxes(ba, bb, min_iou=min_iou)
        if unm_a or unm_b or len(matched) != len(ba):
            raw_m, _, _ = hungarian_align_boxes(ba, bb, min_iou=0.0)
            low_iou = min((m[2] for m in raw_m), default=0.0)
            disagree_rows.append({"canonical_id": cid, "reason": "low_iou", "n_a": len(ba), "n_b": len(bb), "min_iou": round(low_iou, 4)})
            continue

        fused = []
        for ia, ib, _ in matched:
            box_a, box_b = ba[ia], bb[ib]
            if prefer == "a":
                fused.append([float(v) for v in box_a])
            elif prefer == "b":
                fused.append([float(v) for v in box_b])
            elif prefer == "avg":
                fused.append([0.5 * (float(box_a[k]) + float(box_b[k])) for k in range(4)])
            else:
                raise ValueError(f"Unknown --prefer value: {prefer}")
        fused.sort(key=lambda b: (round(b[1] / 50.0), b[0]))

        ok_geom, geom_reason = passes_geometric_sanity(fused, float(w), float(h))
        if not ok_geom:
            disagree_rows.append({"canonical_id": cid, "reason": f"geom:{geom_reason}", "n_a": len(ba), "n_b": len(bb), "min_iou": round(min(m[2] for m in matched), 4)})
            continue

        ious = [m[2] for m in matched]
        yolo_lines = []
        coco["images"].append({
            "id": img_id,
            "file_name": ra["image_path"],
            "canonical_id": cid,
            "width": w,
            "height": h,
        })
        for x, y, bw, bh in fused:
            coco["annotations"].append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": 1,
                "bbox": [round(x, 2), round(y, 2), round(bw, 2), round(bh, 2)],
                "area": round(bw * bh, 2),
                "iscrowd": 0,
            })
            ann_id += 1
            cx = max(0.0, min(1.0, (x + 0.5 * bw) / w))
            cy = max(0.0, min(1.0, (y + 0.5 * bh) / h))
            nw = max(0.0, min(1.0, bw / w))
            nh = max(0.0, min(1.0, bh / h))
            yolo_lines.append(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
        img_id += 1

        agreed_rows.append({
            "canonical_id": cid,
            "series_id": ra.get("series_id") or extract_series_id(cid),
            "image_path": ra["image_path"],
            "width": w,
            "height": h,
            "num_panels": len(fused),
            "min_iou": round(float(min(ious)), 4),
            "mean_iou": round(float(np.mean(ious)), 4),
            "yolo_labels": "\n".join(yolo_lines),
            "source": "two_teacher_consensus",
        })

    teacher_df = pd.DataFrame(agreed_rows)
    teacher_df.to_parquet(out_dir / "two_teacher_consensus.parquet", index=False)
    with open(out_dir / "two_teacher_consensus_coco.json", "w", encoding="utf-8") as f:
        json.dump(coco, f)
    pd.DataFrame(disagree_rows).to_csv(out_dir / "teacher_disagreements.csv", index=False)

    stats = {
        "common_pages": len(common_cids),
        "agreed_kept": len(agreed_rows),
        "disagreed_or_rejected": len(disagree_rows),
    }

    if silver_parquet and silver_parquet.is_file():
        silver_df = pd.read_parquet(silver_parquet)
        if "source" not in silver_df.columns:
            silver_df["source"] = "silver_consensus"
        combined = pd.concat([silver_df, teacher_df], ignore_index=True)
        combined = combined.drop_duplicates(subset=["canonical_id"], keep="last").reset_index(drop=True)
        combined.to_parquet(out_dir / "combined_train.parquet", index=False)

        # Also emit combined COCO JSON from YOLO labels for Faster R-CNN v2
        comb_coco = {"images": [], "annotations": [], "categories": [{"id": 1, "name": "panel"}]}
        c_ann = 1
        for c_img, row in enumerate(combined.itertuples(index=False), start=1):
            w, h = int(row.width), int(row.height)
            comb_coco["images"].append({
                "id": c_img,
                "file_name": row.image_path,
                "canonical_id": row.canonical_id,
                "width": w,
                "height": h,
            })
            for line in str(row.yolo_labels).splitlines():
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                _, cx, cy, nw, nh = [float(v) for v in parts]
                bw, bh = nw * w, nh * h
                x, y = cx * w - 0.5 * bw, cy * h - 0.5 * bh
                comb_coco["annotations"].append({
                    "id": c_ann,
                    "image_id": c_img,
                    "category_id": 1,
                    "bbox": [round(x, 2), round(y, 2), round(bw, 2), round(bh, 2)],
                    "area": round(bw * bh, 2),
                    "iscrowd": 0,
                })
                c_ann += 1
        with open(out_dir / "combined_train_coco.json", "w", encoding="utf-8") as f:
            json.dump(comb_coco, f)
        stats["combined_train_rows"] = len(combined)

    return stats


def main():
    parser = argparse.ArgumentParser(description="Merge two independent VLM box teachers by Hungarian consensus + Silver set.")
    parser.add_argument("--teacher_a", type=str, required=True, help="Primary teacher JSONL (e.g. inkling-2-mini)")
    parser.add_argument("--teacher_b", type=str, required=True, help="Second teacher JSONL (e.g. qwen4-35b-a3b)")
    parser.add_argument("--silver_parquet", type=str, default=None, help="Optional silver_consensus_train.parquet to merge")
    parser.add_argument("--output_dir", type=str, default="data/validated_panel_dataset_v1")
    parser.add_argument("--min_iou", type=float, default=0.85, help="Minimum per-panel IoU between Teacher A & B")
    parser.add_argument("--prefer", choices=["a", "b", "avg"], default="a", help="Which teacher's box edges to keep (default: a = inkling)")
    args = parser.parse_args()

    stats = merge_two_teachers(
        Path(args.teacher_a),
        Path(args.teacher_b),
        Path(args.output_dir),
        silver_parquet=Path(args.silver_parquet) if args.silver_parquet else None,
        min_iou=args.min_iou,
        prefer=args.prefer,
    )
    print(f"Two-teacher consensus merge complete: {stats}")


if __name__ == "__main__":
    main()
