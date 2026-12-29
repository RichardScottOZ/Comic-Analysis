#!/usr/bin/env python3
r"""
Head-to-Head Comic Panel Detector Benchmark (YOLO11m v3 vs CoMix YOLOv8x-mix v2)

Evaluates any Ultralytics YOLO checkpoints (single-class v3 panel models AND
multi-class CoMix models — automatically filtering to the `panel` class ID)
across three test sets using the unified COCO + Hungarian evaluator:
  1. #Guardian 001 (25 pages) vs Inkling-2-Mini / Qwen4 reference boxes
  2. Unseen Series-Disjoint Silver Val (silver_consensus_val_coco.json)
  3. Unseen Hard Pages (Inkling + Qwen4 exact-count consensus with 0.80 <= min_iou < 0.85,
     100% held out from combined_train.parquet which used min_iou >= 0.85!)

Single-line usage:
    python src/tools/benchmark_v3_detectors.py --v3_weights E:\comic_runs\panel_yolo11m_v3\train3\weights\best.pt --comix_weights C:\Users\Richard\OneDrive\GIT\CoMix\benchmarks\weights\yolov8\yolov8x-mix.v2.pt --out_json local_test_output/v3_detector_benchmark.json
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import sys
import json
import time
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "tools"))

from train_panel_detector import evaluate_coco_predictions
from build_validated_panel_dataset import hungarian_align_boxes, vlm_box2d_to_xywh
from batch_qwen_boxes_teacher import load_completed_jsonl


def _find_panel_class_id(names) -> int:
    """Resolve the `panel` class index in both single-class and multi-class CoMix YOLO models."""
    if isinstance(names, dict):
        for k, v in names.items():
            if "panel" in str(v).lower():
                return int(k)
        return 0
    if isinstance(names, (list, tuple)):
        for k, v in enumerate(names):
            if "panel" in str(v).lower():
                return int(k)
    return 0


def _load_guardian_set(
    img_dir: Path,
    ref_dir: Path,
    suffix: str = "_thinkingmachines_inkling-2-mini_boxes_resize_1024_low.json",
) -> Tuple[List[Tuple[int, str, str]], Dict[int, List[List[float]]]]:
    items: List[Tuple[int, str, str]] = []
    gt_by_img: Dict[int, List[List[float]]] = {}
    img_files = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    for idx, img_p in enumerate(img_files, start=1):
        ref_p = ref_dir / f"{img_p.stem}{suffix}"
        if not ref_p.is_file():
            continue
        with Image.open(img_p) as im:
            w, h = im.size
        raw = json.loads(ref_p.read_text(encoding="utf-8"))
        resp = raw.get("response", raw) if isinstance(raw, dict) else {}
        panels = resp.get("panels") or []
        boxes = []
        for p in panels:
            b = vlm_box2d_to_xywh(p.get("box_2d") if isinstance(p, dict) else None, float(w), float(h))
            if b is not None:
                boxes.append(b)
        items.append((idx, str(img_p), img_p.name))
        gt_by_img[idx] = boxes
    return items, gt_by_img


def _load_coco_set(
    coco_json: Path,
    limit: int = 0,
) -> Tuple[List[Tuple[int, str, str]], Dict[int, List[List[float]]]]:
    coco = json.loads(coco_json.read_text(encoding="utf-8"))
    anns_by_img: Dict[int, List[List[float]]] = {}
    for a in coco["annotations"]:
        anns_by_img.setdefault(int(a["image_id"]), []).append([float(v) for v in a["bbox"]])
    items: List[Tuple[int, str, str]] = []
    gt_by_img: Dict[int, List[List[float]]] = {}
    for im in coco["images"]:
        iid = int(im["id"])
        fn = im["file_name"]
        if not os.path.isfile(fn):
            continue
        items.append((iid, fn, im.get("canonical_id", str(iid))))
        gt_by_img[iid] = anns_by_img.get(iid, [])
        if limit and len(items) >= limit:
            break
    return items, gt_by_img


def _load_unseen_hard_set(
    jsonl_a: Path,
    jsonl_b: Path,
    combined_train_parquet: Path,
    limit: int = 300,
) -> Tuple[List[Tuple[int, str, str]], Dict[int, List[List[float]]]]:
    """
    Build a 100% UNSEEN hard-page test set from pages where Inkling & Qwen4 agreed
    on exact count with 0.80 <= min_iou < 0.85 (strictly disjoint from combined_train.parquet!).
    """
    import pandas as pd

    train_cids = set(pd.read_parquet(combined_train_parquet, columns=["canonical_id"])["canonical_id"].tolist())
    ra = load_completed_jsonl(jsonl_a)
    rb = load_completed_jsonl(jsonl_b)
    common = sorted(set(ra) & set(rb))

    items: List[Tuple[int, str, str]] = []
    gt_by_img: Dict[int, List[List[float]]] = {}
    idx = 1
    for cid in common:
        if cid in train_cids:
            continue
        a, b = ra[cid], rb[cid]
        if a.get("status") != "success" or b.get("status") != "success":
            continue
        ba, bb = a.get("boxes_xywh") or [], b.get("boxes_xywh") or []
        if not ba or len(ba) != len(bb) or len(ba) > 16:
            continue
        matched, ua, ub = hungarian_align_boxes(ba, bb, min_iou=0.80)
        if ua or ub or len(matched) != len(ba):
            continue
        img_path = a.get("image_path", "")
        if not os.path.isfile(img_path):
            continue
        # Use average of the two agreeing frontier teachers as ground truth
        avg_boxes = [
            [0.5 * (float(ba[ia][k]) + float(bb[ib][k])) for k in range(4)]
            for ia, ib, _ in matched
        ]
        items.append((idx, img_path, cid))
        gt_by_img[idx] = avg_boxes
        idx += 1
        if limit and len(items) >= limit:
            break
    return items, gt_by_img


def run_yolo_eval(
    model_label: str,
    weights_path: str,
    items: List[Tuple[int, str, str]],
    gt_by_img: Dict[int, List[List[float]]],
    imgsz: int = 768,
    conf_thr: float = 0.05,
    count_conf_thr: float = 0.35,
    batch_size: int = 16,
    device: int = 0,
) -> Dict:
    from ultralytics import YOLO

    model = YOLO(weights_path)
    panel_cls = _find_panel_class_id(model.names)
    preds_by_img: Dict[int, List[Tuple[float, List[float]]]] = {}

    t0 = time.time()
    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        paths = [c[1] for c in chunk]
        results = model.predict(
            source=paths,
            imgsz=imgsz,
            conf=conf_thr,
            iou=0.65,
            classes=[panel_cls],
            device=device,
            half=True,
            verbose=False,
        )
        for (iid, _p, _name), res in zip(chunk, results):
            plist = []
            if res.boxes is not None and len(res.boxes) > 0:
                xyxy = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                for b, s in zip(xyxy, confs):
                    plist.append((float(s), [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])]))
            preds_by_img[iid] = plist

    elapsed = max(time.time() - t0, 1e-6)
    metrics = evaluate_coco_predictions(gt_by_img, preds_by_img, conf_thresh_for_count=count_conf_thr)
    metrics["pages"] = len(items)
    metrics["fps"] = round(len(items) / elapsed, 2)
    metrics["panel_class_id"] = panel_cls
    metrics["model"] = model_label
    return metrics


def main():
    ap = argparse.ArgumentParser(description="Benchmark YOLO11m v3 vs CoMix YOLOv8x-mix v2 on Guardian, Silver Val, and Unseen Hard pages.")
    ap.add_argument("--v3_weights", required=True)
    ap.add_argument("--comix_weights", default=r"C:\Users\Richard\OneDrive\GIT\CoMix\benchmarks\weights\yolov8\yolov8x-mix.v2.pt")
    ap.add_argument("--guardian_dir", default=r"E:\amazon\#Guardian 001")
    ap.add_argument("--guardian_ref_dir", default=r"local_test_output\guardian001_5models_boxes_1024_low")
    ap.add_argument("--silver_val_coco", default=r"data\validated_panel_dataset_v1\silver_consensus_val_coco.json")
    ap.add_argument("--silver_limit", type=int, default=400, help="0 = all 1,210 val pages")
    ap.add_argument("--teacher_a", default=r"data\validated_panel_dataset_v1\hard_teacher_inkling\teacher_results.jsonl")
    ap.add_argument("--teacher_b", default=r"data\validated_panel_dataset_v1\hard_teacher_qwen4\teacher_results.jsonl")
    ap.add_argument("--combined_train", default=r"data\validated_panel_dataset_v1\combined_train.parquet")
    ap.add_argument("--hard_limit", type=int, default=300)
    ap.add_argument("--imgsz", type=int, default=768)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--out_json", default="local_test_output/v3_detector_benchmark.json")
    args = ap.parse_args()

    benchmarks = {}
    if Path(args.guardian_dir).is_dir() and Path(args.guardian_ref_dir).is_dir():
        benchmarks["guardian_001"] = _load_guardian_set(Path(args.guardian_dir), Path(args.guardian_ref_dir))
    if Path(args.silver_val_coco).is_file():
        benchmarks["silver_val_unseen"] = _load_coco_set(Path(args.silver_val_coco), limit=args.silver_limit)
    if Path(args.teacher_a).is_file() and Path(args.teacher_b).is_file() and Path(args.combined_train).is_file():
        benchmarks["hard_pages_unseen"] = _load_unseen_hard_set(
            Path(args.teacher_a), Path(args.teacher_b), Path(args.combined_train), limit=args.hard_limit
        )

    models = [("YOLO11m_v3", args.v3_weights, args.imgsz)]
    if args.comix_weights and Path(args.comix_weights).is_file():
        models.append(("CoMix_YOLOv8x_v2", args.comix_weights, 1024))

    summary: Dict[str, Dict] = {}
    for bname, (items, gt) in benchmarks.items():
        print(f"\n=== Benchmark: {bname} ({len(items)} pages) ===")
        summary[bname] = {}
        for mlabel, mweights, msz in models:
            res = run_yolo_eval(mlabel, mweights, items, gt, imgsz=msz, batch_size=args.batch)
            summary[bname][mlabel] = res
            print(
                f"  {mlabel:18s} | AP50={res['AP50']:.4f} AP75={res['AP75']:.4f} "
                f"mAP50-95={res['mAP50_95']:.4f} | CountAcc={res['exact_count_acc']:.4f} "
                f"MeanIoU={res['mean_hungarian_iou']:.4f} | {res['fps']:.1f} p/s"
            )

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved full benchmark -> {out_p}")


if __name__ == "__main__":
    main()
