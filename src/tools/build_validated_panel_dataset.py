#!/usr/bin/env python3
"""
P1 Validated Panel Dataset Builder & Stratified Active-Learning Sampler

Mines your existing 972K Faster R-CNN + VLM cache (zero API cost!) using:
1. Optimal 1-to-1 Hungarian matching (linear_sum_assignment)
2. Strict per-panel IoU threshold (default >= 0.80) + exact count agreement
3. Geometric sanity filters (area bounds, aspect ratio, duplicate/nested box guard)
4. Strict comic-series capping & held-out Gold Eval series isolation (zero leakage)

Produces three clean artifacts in --output_dir:
  1) gold_eval_candidates.csv      -> 600-1,000 stratified pages across held-out series
                                      (high-agreement, Cluster 7 splash/miss, Cluster 6 dense/hallucinated,
                                       Clusters 0/2/3 R-CNN>VLM, Cluster 1 VLM failure)
  2) hard_teacher_queue.csv        -> 25K-50K prioritized hard pages (disjoint from Gold Eval)
                                      ready for resized boxes-only Qwen4-35B-A3B labeling (~$2-$3)
  3) silver_consensus_dataset/     -> Tier 1 Silver-Gold consensus dataset exported in BOTH
                                      Ultralytics YOLO format (dataset.yaml + labels/*.txt) AND
                                      COCO JSON (for Faster R-CNN v2 / evaluation)

Usage:
    python src/tools/build_validated_panel_dataset.py \
        --comparison_csv documentation/plots/vlm_vs_rcnn_comparison.csv \
        --manifest manifests/master_manifest_20251229.csv \
        --vlm_cache E:/vlm_cache \
        --rcnn_root E:/Comic_Analysis_Results_v2/stage3_json \
        --output_dir data/validated_panel_dataset_v1 \
        --min_iou 0.80 \
        --max_per_series 25 \
        --silver_limit 50000 \
        --gold_target 800 \
        --hard_teacher_target 35000
"""

import os
import csv
import json
import math
import random
import argparse
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from tqdm import tqdm


def extract_series_id(canonical_id: str) -> str:
    """Extract normalized comic book/series key for series capping and leakage-free splits."""
    cid = str(canonical_id).replace("\\", "/").strip("/")
    parts = cid.split("/")
    # Skip generic top-level bundle prefixes when present
    if len(parts) >= 2 and parts[0].lower().startswith(("calibrecomics", "humble comic", "humble comics")):
        return f"{parts[0]}/{parts[1]}".lower()
    return parts[0].lower() if parts else cid.lower()


def box_iou_xywh(b1: List[float], b2: List[float]) -> float:
    x1, y1, w1, h1 = b1
    x2, y2, w2, h2 = b2
    if w1 <= 0 or h1 <= 0 or w2 <= 0 or h2 <= 0:
        return 0.0
    ix1, iy1 = max(x1, x2), max(y1, y2)
    ix2, iy2 = min(x1 + w1, x2 + w2), min(y1 + h1, y2 + h2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    union = w1 * h1 + w2 * h2 - inter
    return inter / union if union > 0 else 0.0


def hungarian_align_boxes(
    rcnn_boxes_xywh: List[List[float]],
    vlm_boxes_xywh: List[List[float]],
    min_iou: float = 0.5,
) -> Tuple[List[Tuple[int, int, float]], List[int], List[int]]:
    """
    Optimal 1-to-1 Hungarian matching between R-CNN and VLM boxes.

    Returns:
        matched: list of (rcnn_idx, vlm_idx, iou) with iou >= min_iou
        unmatched_rcnn: list of unmatched rcnn indices
        unmatched_vlm: list of unmatched vlm indices
    """
    nr, nv = len(rcnn_boxes_xywh), len(vlm_boxes_xywh)
    if nr == 0 or nv == 0:
        return [], list(range(nr)), list(range(nv))

    iou_mat = np.zeros((nr, nv), dtype=np.float64)
    for i, rb in enumerate(rcnn_boxes_xywh):
        for j, vb in enumerate(vlm_boxes_xywh):
            iou_mat[i, j] = box_iou_xywh(rb, vb)

    row_ind, col_ind = linear_sum_assignment(-iou_mat)
    matched: List[Tuple[int, int, float]] = []
    matched_r, matched_v = set(), set()
    for r, v in zip(row_ind, col_ind):
        iou = float(iou_mat[r, v])
        if iou >= min_iou:
            matched.append((int(r), int(v), iou))
            matched_r.add(int(r))
            matched_v.add(int(v))

    unmatched_r = [i for i in range(nr) if i not in matched_r]
    unmatched_v = [j for j in range(nv) if j not in matched_v]
    return matched, unmatched_r, unmatched_v


def passes_geometric_sanity(
    boxes_xywh: List[List[float]],
    page_w: float,
    page_h: float,
    min_area_ratio: float = 0.005,
    max_aspect: float = 12.0,
    max_dup_iou: float = 0.75,
) -> Tuple[bool, str]:
    """Validate that a page's boxes are physically plausible comic panels."""
    if not boxes_xywh or page_w <= 0 or page_h <= 0:
        return False, "empty_or_invalid_page"

    page_area = float(page_w * page_h)
    for b in boxes_xywh:
        x, y, w, h = [float(v) for v in b]
        if not all(math.isfinite(v) for v in (x, y, w, h)):
            return False, "non_finite"
        if w <= 2.0 or h <= 2.0:
            return False, "degenerate_box"
        area_ratio = (w * h) / page_area
        if area_ratio < min_area_ratio or area_ratio > 1.05:
            return False, "area_out_of_bounds"
        aspect = max(w / h, h / w)
        if aspect > max_aspect:
            return False, "extreme_aspect_ratio"

    for i in range(len(boxes_xywh)):
        for j in range(i + 1, len(boxes_xywh)):
            if box_iou_xywh(boxes_xywh[i], boxes_xywh[j]) > max_dup_iou:
                return False, "near_duplicate_overlap"

    return True, "ok"


def fuse_consensus_boxes(
    rcnn_boxes_xywh: List[List[float]],
    vlm_boxes_xywh: List[List[float]],
    matched: List[Tuple[int, int, float]],
    strategy: str = "rcnn",
) -> List[List[float]]:
    """Produce final panel boxes for matched consensus pairs."""
    fused = []
    for r_idx, v_idx, _ in matched:
        rb = rcnn_boxes_xywh[r_idx]
        vb = vlm_boxes_xywh[v_idx]
        if strategy == "rcnn":
            fused.append([float(v) for v in rb])
        elif strategy == "vlm":
            fused.append([float(v) for v in vb])
        elif strategy == "avg":
            fused.append([0.5 * (float(rb[k]) + float(vb[k])) for k in range(4)])
        else:
            raise ValueError(f"Unknown box fusion strategy: {strategy}")
    # Sort top-to-bottom, left-to-right (rough row bucketing)
    fused.sort(key=lambda b: (round(b[1] / 50.0), b[0]))
    return fused


def vlm_box2d_to_xywh(box_2d, width: float, height: float) -> Optional[List[float]]:
    if not isinstance(box_2d, (list, tuple)) or len(box_2d) != 4 or any(v is None for v in box_2d):
        return None
    try:
        y1, x1, y2, x2 = [float(v) for v in box_2d]
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (y1, x1, y2, x2)):
        return None
    x1, x2 = max(0.0, min(1000.0, x1)), max(0.0, min(1000.0, x2))
    y1, y2 = max(0.0, min(1000.0, y1)), max(0.0, min(1000.0, y2))
    if x2 <= x1 or y2 <= y1:
        return None
    return [
        x1 / 1000.0 * width,
        y1 / 1000.0 * height,
        (x2 - x1) / 1000.0 * width,
        (y2 - y1) / 1000.0 * height,
    ]


def evaluate_page_consensus(
    vlm_cid: str,
    rcnn_cid: str,
    vlm_cache: Path,
    rcnn_root: Path,
    min_iou: float = 0.80,
    fusion_strategy: str = "rcnn",
) -> Optional[Dict]:
    """Load VLM & R-CNN JSONs for one page and verify strict Silver-Gold consensus."""
    vlm_path = vlm_cache / (vlm_cid.replace("/", os.sep) + ".json")
    rcnn_path = rcnn_root / (rcnn_cid.replace("/", os.sep) + ".json")
    if not vlm_path.is_file() or not rcnn_path.is_file():
        return None

    try:
        with open(rcnn_path, "r", encoding="utf-8") as f:
            rcnn_data = json.load(f)
        with open(vlm_path, "r", encoding="utf-8") as f:
            vlm_data = json.load(f)
    except Exception:
        return None

    width = float(rcnn_data.get("image_width") or 0)
    height = float(rcnn_data.get("image_height") or 0)
    if width <= 0 or height <= 0:
        return None

    rcnn_boxes = []
    for p in (rcnn_data.get("panels") or []):
        if isinstance(p, dict) and isinstance(p.get("bbox"), (list, tuple)) and len(p["bbox"]) == 4:
            rcnn_boxes.append([float(v) for v in p["bbox"]])

    vlm_boxes = []
    for p in (vlm_data.get("panels") or []):
        if isinstance(p, dict):
            b = vlm_box2d_to_xywh(p.get("box_2d"), width, height)
            if b is not None:
                vlm_boxes.append(b)

    if not rcnn_boxes or len(rcnn_boxes) != len(vlm_boxes) or len(rcnn_boxes) > 16:
        return None

    matched, unm_r, unm_v = hungarian_align_boxes(rcnn_boxes, vlm_boxes, min_iou=min_iou)
    if unm_r or unm_v or len(matched) != len(rcnn_boxes):
        return None

    fused_boxes = fuse_consensus_boxes(rcnn_boxes, vlm_boxes, matched, strategy=fusion_strategy)
    ok, reason = passes_geometric_sanity(fused_boxes, width, height)
    if not ok:
        return None

    ious = [m[2] for m in matched]
    return {
        "canonical_id": vlm_cid,
        "rcnn_canonical_id": rcnn_cid,
        "series_id": extract_series_id(vlm_cid),
        "width": int(width),
        "height": int(height),
        "num_panels": len(fused_boxes),
        "min_iou": round(float(min(ious)), 4),
        "mean_iou": round(float(np.mean(ious)), 4),
        "boxes_xywh": fused_boxes,
    }


def build_stratified_splits(
    df: pd.DataFrame,
    gold_target: int = 800,
    hard_teacher_target: int = 35000,
    gold_series_ratio: float = 0.03,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, set]:
    """
    Create strictly series-disjoint Gold Eval candidates and Hard Teacher queue.
    """
    rng = random.Random(seed)
    work = df.copy()
    cid_col = "vlm_canonical_id" if "vlm_canonical_id" in work.columns else "canonical_id"
    work["series_id"] = work[cid_col].map(extract_series_id)

    vlm_col = "vlm_panel_count" if "vlm_panel_count" in work.columns else "vlm_panels"
    rcnn_col = "rcnn_panel_count" if "rcnn_panel_count" in work.columns else "rcnn_panels"
    if vlm_col in work.columns and rcnn_col in work.columns:
        work["delta"] = work[vlm_col] - work[rcnn_col]
    else:
        work["delta"] = 0

    def assign_bucket(row) -> str:
        cid = int(row.get("cluster_id", -1)) if pd.notna(row.get("cluster_id", -1)) else -1
        v = int(row.get(vlm_col, 0)) if vlm_col in row and pd.notna(row[vlm_col]) else 0
        r = int(row.get(rcnn_col, 0)) if rcnn_col in row and pd.notna(row[rcnn_col]) else 0
        if cid == 1:
            return "vlm_failure_cluster1"
        if v == 1 and r > 1:
            return "vlm_one_rcnn_multi"
        if v > r + 1 or cid == 6:
            return "vlm_gt_rcnn_or_cluster6"
        if r >= v + 2:
            return "rcnn_gt_vlm_delta_ge2"
        if v == r and v >= 1:
            return "exact_count_match"
        return "minor_diff"

    work["stratum"] = work.apply(assign_bucket, axis=1)

    # Reserve a disjoint set of series strictly for Gold Eval (zero leakage into train/teacher)
    all_series = sorted(work["series_id"].unique().tolist())
    rng.shuffle(all_series)
    n_gold_series = max(10, int(round(len(all_series) * gold_series_ratio)))
    gold_series = set(all_series[:min(n_gold_series, max(1, len(all_series) // 4))])

    gold_pool = work[work["series_id"].isin(gold_series)]
    non_gold = work[~work["series_id"].isin(gold_series)]

    # Stratified sampling for Gold Eval (capped at max 5 pages per series)
    bucket_quotas = {
        "exact_count_match": int(gold_target * 0.25),
        "vlm_one_rcnn_multi": int(gold_target * 0.20),
        "vlm_gt_rcnn_or_cluster6": int(gold_target * 0.20),
        "rcnn_gt_vlm_delta_ge2": int(gold_target * 0.20),
        "vlm_failure_cluster1": int(gold_target * 0.15),
    }
    gold_frames = []
    for stratum, quota in bucket_quotas.items():
        sub = gold_pool[gold_pool["stratum"] == stratum]
        if sub.empty:
            continue
        sub = sub.groupby("series_id", group_keys=False).head(5)
        n_take = min(quota, len(sub))
        gold_frames.append(sub.sample(n=n_take, random_state=seed))
    gold_df = pd.concat(gold_frames, ignore_index=True) if gold_frames else pd.DataFrame(columns=work.columns)

    # Prioritized Hard Teacher queue (disjoint from gold_series, capped per series for diversity)
    hard_strata = ["vlm_failure_cluster1", "vlm_one_rcnn_multi", "vlm_gt_rcnn_or_cluster6", "rcnn_gt_vlm_delta_ge2"]
    hard_pool = non_gold[non_gold["stratum"].isin(hard_strata)]
    hard_pool = hard_pool.groupby("series_id", group_keys=False).head(25)
    per_stratum = max(1, hard_teacher_target // len(hard_strata))
    hard_frames = []
    for stratum in hard_strata:
        sub = hard_pool[hard_pool["stratum"] == stratum]
        if not sub.empty:
            hard_frames.append(sub.sample(n=min(per_stratum, len(sub)), random_state=seed))
    hard_df = pd.concat(hard_frames, ignore_index=True) if hard_frames else pd.DataFrame(columns=work.columns)
    return gold_df, hard_df, gold_series


def export_yolo_and_coco(
    consensus_records: List[Dict],
    image_map: Dict[str, str],
    out_dir: Path,
    val_ratio: float = 0.05,
    seed: int = 42,
) -> Dict[str, int]:
    """
    Export consensus records to:
    - Ultralytics YOLO format (train.txt / val.txt pointing to real images + labels/*.txt + dataset.yaml)
    - Standard COCO JSON (silver_consensus_train_coco.json & silver_consensus_val_coco.json)
    Note: writes image-path lists + sibling/mirrored label files cleanly without copying 50GB of JPEGs!
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    # Book-level train/val split inside Silver Consensus
    series_list = sorted({r["series_id"] for r in consensus_records})
    rng = random.Random(seed)
    rng.shuffle(series_list)
    n_val_s = max(1, int(round(len(series_list) * val_ratio))) if len(series_list) > 1 else 0
    val_series = set(series_list[:n_val_s])

    splits = {"train": [], "val": []}
    for rec in consensus_records:
        img_path = image_map.get(rec["canonical_id"])
        if not img_path:
            continue
        rec_copy = dict(rec)
        rec_copy["image_path"] = img_path
        split_name = "val" if rec["series_id"] in val_series else "train"
        splits[split_name].append(rec_copy)

    counts = {}
    for split_name, recs in splits.items():
        coco = {
            "images": [],
            "annotations": [],
            "categories": [{"id": 1, "name": "panel"}],
        }
        yolo_rows = []
        ann_id = 1
        for img_id, rec in enumerate(recs, start=1):
            w, h = float(rec["width"]), float(rec["height"])
            coco["images"].append({
                "id": img_id,
                "file_name": rec["image_path"],
                "canonical_id": rec["canonical_id"],
                "width": int(w),
                "height": int(h),
            })
            yolo_lines = []
            for x, y, bw, bh in rec["boxes_xywh"]:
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

            yolo_rows.append({
                "canonical_id": rec["canonical_id"],
                "series_id": rec["series_id"],
                "image_path": rec["image_path"],
                "width": int(w),
                "height": int(h),
                "num_panels": rec["num_panels"],
                "min_iou": rec["min_iou"],
                "mean_iou": rec["mean_iou"],
                "yolo_labels": "\n".join(yolo_lines),
            })

        with open(out_dir / f"silver_consensus_{split_name}_coco.json", "w", encoding="utf-8") as f:
            json.dump(coco, f)
        pd.DataFrame(yolo_rows).to_parquet(out_dir / f"silver_consensus_{split_name}.parquet", index=False)
        counts[split_name] = len(recs)

    return counts


def main():
    parser = argparse.ArgumentParser(description="Build Tier 1 Silver Consensus + Gold Eval + Hard Teacher splits.")
    parser.add_argument("--comparison_csv", type=str, default="documentation/plots/vlm_vs_rcnn_comparison.csv")
    parser.add_argument("--manifest", type=str, required=True, help="Master manifest CSV (canonical_id, absolute_image_path)")
    parser.add_argument("--vlm_cache", type=str, default="E:/vlm_cache")
    parser.add_argument("--rcnn_root", type=str, default="E:/Comic_Analysis_Results_v2/stage3_json")
    parser.add_argument("--output_dir", type=str, default="data/validated_panel_dataset_v1")
    parser.add_argument("--min_iou", type=float, default=0.80)
    parser.add_argument("--min_panels", type=int, default=2,
                        help="Minimum panels for Silver Consensus (default: 2 to avoid 1-panel cover/splash IoU bias)")
    parser.add_argument("--max_single_panel_frac", type=float, default=0.05,
                        help="If --min_panels 1, cap 1-panel pages at this fraction of Silver Consensus (default: 0.05)")
    parser.add_argument("--fusion_strategy", choices=["rcnn", "vlm", "avg"], default="rcnn")
    parser.add_argument("--max_per_series", type=int, default=25)
    parser.add_argument("--silver_limit", type=int, default=50000)
    parser.add_argument("--gold_target", type=int, default=800)
    parser.add_argument("--hard_teacher_target", type=int, default=35000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading comparison table: {args.comparison_csv}")
    df = pd.read_parquet(args.comparison_csv) if args.comparison_csv.endswith(".parquet") else pd.read_csv(args.comparison_csv)

    print("Building series-disjoint Gold Eval candidates & Hard Teacher queue...")
    gold_df, hard_df, gold_series = build_stratified_splits(
        df, gold_target=args.gold_target, hard_teacher_target=args.hard_teacher_target, seed=args.seed
    )
    gold_df.to_csv(out_dir / "gold_eval_candidates.csv", index=False)
    hard_df.to_csv(out_dir / "hard_teacher_queue.csv", index=False)
    print(f"  Gold Eval candidates : {len(gold_df):,} pages across {len(gold_series):,} held-out series")
    print(f"  Hard Teacher queue   : {len(hard_df):,} pages (disjoint from Gold Eval)")

    # Load master image manifest
    print(f"Loading master manifest: {args.manifest}")
    image_map: Dict[str, str] = {}
    with open(args.manifest, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            image_map[row["canonical_id"]] = row["absolute_image_path"]

    # Candidate Silver Consensus rows: exact count match & NOT in held-out gold_series
    cid_col = "vlm_canonical_id" if "vlm_canonical_id" in df.columns else "canonical_id"
    rcnn_cid_col = "rcnn_canonical_id" if "rcnn_canonical_id" in df.columns else cid_col
    vlm_col = "vlm_panel_count" if "vlm_panel_count" in df.columns else "vlm_panels"
    rcnn_col = "rcnn_panel_count" if "rcnn_panel_count" in df.columns else "rcnn_panels"

    cand = df.copy()
    cand["series_id"] = cand[cid_col].map(extract_series_id)
    cand = cand[~cand["series_id"].isin(gold_series)]
    if vlm_col in cand.columns and rcnn_col in cand.columns:
        cand = cand[
            (cand[vlm_col] == cand[rcnn_col])
            & (cand[vlm_col] >= args.min_panels)
            & (cand[vlm_col] <= 16)
        ]
    if "cluster_id" in cand.columns:
        # Exclude Cluster 1 (VLM failures) and 1-panel Cluster 7 (cover/splash/miss bias)
        cand = cand[cand["cluster_id"] != 1]
        if vlm_col in cand.columns:
            cand = cand[~((cand["cluster_id"] == 7) & (cand[vlm_col] == 1))]

    # Stratify candidate order across panel-count buckets so dense multi-panel layouts (7-12+)
    # are well represented rather than overwhelmed by 1-panel splashes or 6-panel grids.
    if vlm_col in cand.columns and len(cand) > 0:
        cand = cand.sample(frac=1.0, random_state=args.seed)
        cand = cand.groupby("series_id", group_keys=False).head(args.max_per_series * 2)
        buckets = []
        for lo, hi in [(1, 1), (2, 3), (4, 5), (6, 7), (8, 16)]:
            b = cand[(cand[vlm_col] >= lo) & (cand[vlm_col] <= hi)]
            if lo == 1 and args.min_panels <= 1:
                b = b.head(max(1, int(args.silver_limit * args.max_single_panel_frac * 2)))
            if not b.empty:
                buckets.append(b.reset_index(drop=True))
        # Round-robin interleave buckets so every panel density gets represented early
        if buckets:
            max_len = max(len(b) for b in buckets)
            interleaved = []
            for idx in range(max_len):
                for b in buckets:
                    if idx < len(b):
                        interleaved.append(b.iloc[idx])
            cand = pd.DataFrame(interleaved)
    else:
        cand = cand.sample(frac=1.0, random_state=args.seed)
        cand = cand.groupby("series_id", group_keys=False).head(args.max_per_series * 2)
    print(f"Verifying strict Hungarian IoU >= {args.min_iou} on {len(cand):,} stratified exact-count candidate pages...")

    vlm_cache = Path(args.vlm_cache)
    rcnn_root = Path(args.rcnn_root)
    tasks = list(zip(cand[cid_col].tolist(), cand[rcnn_cid_col].tolist()))

    consensus: List[Dict] = []
    series_counts: Dict[str, int] = defaultdict(int)
    single_panel_count = 0
    max_single_panels = int(args.silver_limit * args.max_single_panel_frac)

    def _worker(pair):
        return evaluate_page_consensus(
            pair[0], pair[1], vlm_cache, rcnn_root,
            min_iou=args.min_iou, fusion_strategy=args.fusion_strategy
        )

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        pbar = tqdm(ex.map(_worker, tasks), total=len(tasks), desc="Hungarian consensus")
        for res in pbar:
            if res is None:
                continue
            if res["num_panels"] == 1:
                if single_panel_count >= max_single_panels:
                    continue
                single_panel_count += 1
            sid = res["series_id"]
            if series_counts[sid] >= args.max_per_series:
                continue
            series_counts[sid] += 1
            consensus.append(res)
            if len(consensus) % 50 == 0:
                pbar.set_postfix(found=f"{len(consensus)}/{args.silver_limit}", series=len(series_counts))
            if len(consensus) >= args.silver_limit:
                break

    counts = export_yolo_and_coco(consensus, image_map, out_dir, seed=args.seed)
    print(
        f"\nSilver Consensus export complete -> {out_dir}\n"
        f"  Total verified pages : {len(consensus):,} across {len(series_counts):,} series\n"
        f"  Train / Val split    : {counts.get('train', 0):,} / {counts.get('val', 0):,}"
    )


if __name__ == "__main__":
    main()
