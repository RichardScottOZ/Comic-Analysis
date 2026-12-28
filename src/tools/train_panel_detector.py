#!/usr/bin/env python3
"""
Fast Laptop-Friendly Comic Panel Detector Trainer & Unified Gold Evaluator

Designed specifically for a single RTX 4090 Laptop GPU (avoiding slow DINOv2-DETR
training on 1.2M images): train on 30K-60K high-precision pages (Public Gold +
Tier 1 Silver Consensus + Tier 2B Qwen4 Hard-Page Labels), then run FP16 local
inference across all 1.2M pages in ~3-6 hours for $0.

Supports TWO battle-tested CNN/modern-head comic detectors:
  1. --arch yolo           Ultralytics YOLO11m / YOLO11l OR warm-start from your
                           CoMix YOLOv8x checkpoint (e.g. yolov8x-mix.v2.pt).
                           Uses letterbox aspect-ratio preservation & flipud=0.0.
  2. --arch fasterrcnn_v2  Torchvision Faster R-CNN ResNet50-FPN-v2 with
                           aspect-ratio-preserving resize (NO 1024x1024 squashing),
                           AMP FP16, and CosineAnnealingLR.

Also provides a unified Gold COCO Evaluator (`evaluate_coco_predictions`) that scores
ANY detector (existing CoMix Faster R-CNN, YOLOv8x-mix, new YOLO11, Faster R-CNN v2,
or VLM JSON predictions) on the exact same held-out Gold Benchmark:
  - AP@50, AP@75, mAP@50:95
  - Exact Panel-Count Accuracy, Mean |count_pred - count_gt|
  - Mean Hungarian-Matched IoU

Usage:
    # 1) Fine-tune YOLO11m (or warm-start from CoMix yolov8x-mix.v2.pt)
    python src/tools/train_panel_detector.py \
        --arch yolo \
        --weights yolo11m.pt \
        --train_parquet data/validated_panel_dataset_v1/silver_consensus_train.parquet \
        --val_parquet data/validated_panel_dataset_v1/silver_consensus_val.parquet \
        --work_dir runs/panel_yolo11m \
        --imgsz 960 --epochs 25 --batch 16

    # 2) Train Faster R-CNN ResNet50-FPN-v2 (aspect-ratio preserving, AMP FP16)
    python src/tools/train_panel_detector.py \
        --arch fasterrcnn_v2 \
        --train_coco data/validated_panel_dataset_v1/silver_consensus_train_coco.json \
        --val_coco data/validated_panel_dataset_v1/silver_consensus_val_coco.json \
        --work_dir runs/panel_frcnn_v2 \
        --epochs 12 --batch 4 --lr 2e-4
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import json
import math
import shutil
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from scipy.optimize import linear_sum_assignment


# ============================================================================
# UNIFIED COCO PANEL DETECTOR EVALUATOR (mAP@50, AP@75, mAP@50:95, Count Acc)
# ============================================================================

def _box_iou_xywh(a: List[float], b: List[float]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    if aw <= 0 or ah <= 0 or bw <= 0 or bh <= 0:
        return 0.0
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def _compute_ap_at_iou(
    gt_by_img: Dict[int, List[List[float]]],
    pred_list: List[Tuple[int, float, List[float]]],
    iou_thr: float,
) -> float:
    """Compute COCO-style 101-point interpolated AP at a single IoU threshold."""
    total_gt = sum(len(v) for v in gt_by_img.values())
    if total_gt == 0:
        return 1.0 if not pred_list else 0.0
    if not pred_list:
        return 0.0

    preds_sorted = sorted(pred_list, key=lambda x: -x[1])
    matched_flags = {img_id: np.zeros(len(boxes), dtype=bool) for img_id, boxes in gt_by_img.items()}

    tps = np.zeros(len(preds_sorted), dtype=np.float64)
    fps = np.zeros(len(preds_sorted), dtype=np.float64)

    for idx, (img_id, _score, pbox) in enumerate(preds_sorted):
        gt_boxes = gt_by_img.get(img_id, [])
        best_iou = -1.0
        best_j = -1
        for j, gbox in enumerate(gt_boxes):
            if matched_flags[img_id][j]:
                continue
            iou = _box_iou_xywh(pbox, gbox)
            if iou > best_iou:
                best_iou = iou
                best_j = j
        if best_iou >= iou_thr and best_j >= 0:
            tps[idx] = 1.0
            matched_flags[img_id][best_j] = True
        else:
            fps[idx] = 1.0

    cum_tp = np.cumsum(tps)
    cum_fp = np.cumsum(fps)
    recalls = cum_tp / total_gt
    precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)

    # 101-point COCO interpolation
    recall_thresholds = np.linspace(0.0, 1.0, 101)
    ap = 0.0
    for r in recall_thresholds:
        mask = recalls >= r
        ap += float(np.max(precisions[mask])) if np.any(mask) else 0.0
    return ap / 101.0


def evaluate_coco_predictions(
    gt_by_img: Dict[int, List[List[float]]],
    preds_by_img: Dict[int, List[Tuple[float, List[float]]]],
    count_conf_thr: float = 0.5,
) -> Dict[str, float]:
    """
    Evaluate panel predictions against Ground-Truth COCO boxes.

    Args:
        gt_by_img:    {image_id: [[x, y, w, h], ...]}
        preds_by_img: {image_id: [(score, [x, y, w, h]), ...]}
        count_conf_thr: confidence cutoff used for exact-count & Hungarian IoU metrics
    """
    flat_preds: List[Tuple[int, float, List[float]]] = []
    for img_id, plist in preds_by_img.items():
        for score, box in plist:
            flat_preds.append((img_id, float(score), [float(v) for v in box]))

    iou_thrs = [0.50 + 0.05 * k for k in range(10)]
    aps = {round(t, 2): _compute_ap_at_iou(gt_by_img, flat_preds, t) for t in iou_thrs}

    exact_counts = []
    abs_count_errs = []
    matched_ious = []
    for img_id, gboxes in gt_by_img.items():
        pboxes = [b for s, b in preds_by_img.get(img_id, []) if s >= count_conf_thr]
        exact_counts.append(1.0 if len(pboxes) == len(gboxes) else 0.0)
        abs_count_errs.append(abs(len(pboxes) - len(gboxes)))
        if gboxes and pboxes:
            mat = np.zeros((len(gboxes), len(pboxes)), dtype=np.float64)
            for i, gb in enumerate(gboxes):
                for j, pb in enumerate(pboxes):
                    mat[i, j] = _box_iou_xywh(gb, pb)
            ri, ci = linear_sum_assignment(-mat)
            matched_ious.extend(float(mat[r, c]) for r, c in zip(ri, ci))

    return {
        "AP50": round(aps[0.50], 4),
        "AP75": round(aps[0.75], 4),
        "mAP50_95": round(float(np.mean(list(aps.values()))), 4),
        "exact_count_acc": round(float(np.mean(exact_counts)) if exact_counts else 0.0, 4),
        "mae_panel_count": round(float(np.mean(abs_count_errs)) if abs_count_errs else 0.0, 4),
        "mean_hungarian_iou": round(float(np.mean(matched_ious)) if matched_ious else 0.0, 4),
        "num_images": len(gt_by_img),
    }


# ============================================================================
# FASTER R-CNN RESNET50-FPN-V2 DATASET & TRAINER (ASPECT-RATIO PRESERVING)
# ============================================================================

class CocoPanelDataset(Dataset):
    """Loads COCO-format single-class panel annotations without squashing aspect ratio."""

    def __init__(self, coco_json_path: str):
        with open(coco_json_path, "r", encoding="utf-8") as f:
            coco = json.load(f)
        self.images = coco["images"]
        self.anns_by_img: Dict[int, List[Dict]] = {im["id"]: [] for im in self.images}
        for ann in coco["annotations"]:
            self.anns_by_img.setdefault(ann["image_id"], []).append(ann)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        im_info = self.images[idx]
        img = Image.open(im_info["file_name"]).convert("RGB")
        arr = np.asarray(img, dtype=np.float32) / 255.0
        img_tensor = torch.from_numpy(arr).permute(2, 0, 1)  # (3, H, W) native aspect ratio!

        boxes = []
        for ann in self.anns_by_img.get(im_info["id"], []):
            x, y, w, h = ann["bbox"]
            if w > 1.0 and h > 1.0:
                boxes.append([x, y, x + w, y + h])

        if boxes:
            boxes_t = torch.tensor(boxes, dtype=torch.float32)
            labels_t = torch.ones((len(boxes),), dtype=torch.int64)
        else:
            boxes_t = torch.zeros((0, 4), dtype=torch.float32)
            labels_t = torch.zeros((0,), dtype=torch.int64)

        target = {
            "boxes": boxes_t,
            "labels": labels_t,
            "image_id": torch.tensor([im_info["id"]], dtype=torch.int64),
        }
        return img_tensor, target


def build_fasterrcnn_v2(num_classes: int = 2, min_size: int = 800, max_size: int = 1333):
    """
    Faster R-CNN ResNet50-FPN-v2 with torchvision GeneralizedRCNNTransform
    preserving original comic aspect ratios (min_size=800, max_size=1333).
    """
    from torchvision.models.detection import (
        fasterrcnn_resnet50_fpn_v2,
        FasterRCNN_ResNet50_FPN_V2_Weights,
    )
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

    model = fasterrcnn_resnet50_fpn_v2(
        weights=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT,
        min_size=min_size,
        max_size=max_size,
    )
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


def train_fasterrcnn_v2(args):
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    train_ds = CocoPanelDataset(args.train_coco)
    val_ds = CocoPanelDataset(args.val_coco)
    collate = lambda b: tuple(zip(*b))
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=args.workers, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=args.workers, collate_fn=collate)

    model = build_fasterrcnn_v2(num_classes=2, min_size=args.min_size, max_size=args.max_size).to(device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    best_map = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for imgs, targets in train_loader:
            imgs = [im.to(device) for im in imgs]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                loss_dict = model(imgs, targets)
                loss = sum(loss_dict.values())
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.item())
        scheduler.step()

        # Validation evaluation
        model.eval()
        gt_by_img: Dict[int, List[List[float]]] = {}
        preds_by_img: Dict[int, List[Tuple[float, List[float]]]] = {}
        with torch.no_grad():
            for imgs, targets in val_loader:
                imgs_dev = [im.to(device) for im in imgs]
                outputs = model(imgs_dev)
                for tgt, out in zip(targets, outputs):
                    iid = int(tgt["image_id"].item())
                    gt_by_img[iid] = [
                        [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])]
                        for b in tgt["boxes"].tolist()
                    ]
                    preds_by_img[iid] = [
                        (float(s), [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])])
                        for s, b in zip(out["scores"].cpu().tolist(), out["boxes"].cpu().tolist())
                        if s >= 0.05
                    ]

        metrics = evaluate_coco_predictions(gt_by_img, preds_by_img)
        print(f"Epoch {epoch}/{args.epochs} | train_loss={running_loss / max(len(train_loader), 1):.4f} | val={metrics}")
        if metrics["mAP50_95"] > best_map:
            best_map = metrics["mAP50_95"]
            torch.save(model.state_dict(), work_dir / "best_fasterrcnn_v2.pth")
            with open(work_dir / "best_metrics.json", "w", encoding="utf-8") as f:
                json.dump(metrics, f, indent=2)


# ============================================================================
# ULTRALYTICS YOLO11 / YOLOv8 MATERIALIZER & TRAINER (FAST LAPTOP GPU)
# ============================================================================

def materialize_yolo_dataset(train_parquet: str, val_parquet: str, out_dir: Path) -> Path:
    """
    Create an Ultralytics-compatible dataset directory using zero-copy NTFS/POSIX
    hardlinks (falling back to copy only across drives) from Parquet tables exported
    by build_validated_panel_dataset.py / merge_two_teachers_consensus.py.
    """
    import pandas as pd
    try:
        from tqdm import tqdm
    except ImportError:
        tqdm = lambda it, **kw: it

    out_dir.mkdir(parents=True, exist_ok=True)
    for split_name, pq_path in [("train", train_parquet), ("val", val_parquet)]:
        df = pd.read_parquet(pq_path)
        img_dir = out_dir / "images" / split_name
        lbl_dir = out_dir / "labels" / split_name
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        existing_imgs = set(os.listdir(img_dir))
        existing_lbls = set(os.listdir(lbl_dir))
        n_linked = n_copied = n_reused = n_missing = 0

        print(f"[yolo] Materializing {split_name} split ({len(df):,} pages) -> {out_dir}")
        for idx, row in enumerate(tqdm(df.itertuples(index=False), total=len(df), desc=f"YOLO {split_name}", unit="img")):
            src = Path(row.image_path)
            ext = src.suffix.lower() or ".jpg"
            stem = f"{split_name}_{idx:07d}"
            img_name = f"{stem}{ext}"
            lbl_name = f"{stem}.txt"
            if img_name in existing_imgs and lbl_name in existing_lbls:
                n_reused += 1
                continue

            dst_img = img_dir / img_name
            dst_lbl = lbl_dir / lbl_name
            if img_name not in existing_imgs:
                try:
                    os.link(src, dst_img)
                    n_linked += 1
                except FileNotFoundError:
                    n_missing += 1
                    continue
                except FileExistsError:
                    n_reused += 1
                except OSError:
                    try:
                        shutil.copy2(src, dst_img)
                        n_copied += 1
                    except FileNotFoundError:
                        n_missing += 1
                        continue
            dst_lbl.write_text(str(row.yolo_labels), encoding="utf-8")

        print(
            f"[yolo] {split_name} done: linked={n_linked:,} copied={n_copied:,} "
            f"reused={n_reused:,} missing={n_missing:,}"
        )

    yaml_path = out_dir / "dataset.yaml"
    yaml_path.write_text(
        f"path: {out_dir.resolve().as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"names:\n"
        f"  0: panel\n",
        encoding="utf-8",
    )
    return yaml_path


def train_yolo(args):
    from ultralytics import YOLO

    work_dir = Path(args.work_dir)
    if args.data_yaml:
        yaml_path = Path(args.data_yaml)
    else:
        if not args.train_parquet or not args.val_parquet:
            raise ValueError("Provide either --data_yaml or both --train_parquet and --val_parquet")
        yaml_path = materialize_yolo_dataset(args.train_parquet, args.val_parquet, work_dir / "yolo_data")

    model = YOLO(args.weights)
    # Comic-specific augmentation defaults:
    # - rect=True preserves 2:3 comic aspect ratios (no square squashing!)
    # - flipud=0.0 preserves top-to-bottom comic page layout
    # - degrees=2.0 matches slight real-world scan skew
    model.train(
        data=str(yaml_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.gpu,
        workers=args.workers,
        project=str(work_dir),
        name="train",
        rect=True,
        flipud=0.0,
        fliplr=0.5,
        degrees=2.0,
        mosaic=0.5,
        close_mosaic=5,
        amp=True,
        cos_lr=True,
    )


def main():
    parser = argparse.ArgumentParser(description="Train fast laptop-friendly comic panel detector (YOLO11/v8 or Faster R-CNN v2).")
    parser.add_argument("--arch", choices=["yolo", "fasterrcnn_v2"], required=True)
    parser.add_argument("--work_dir", type=str, default="runs/panel_detector")
    # YOLO args
    parser.add_argument("--weights", type=str, default="yolo11m.pt", help="YOLO weights or CoMix yolov8x-mix.v2.pt")
    parser.add_argument("--data_yaml", type=str, default=None)
    parser.add_argument("--train_parquet", type=str, default=None)
    parser.add_argument("--val_parquet", type=str, default=None)
    parser.add_argument("--imgsz", type=int, default=960)
    # Faster R-CNN v2 args
    parser.add_argument("--train_coco", type=str, default=None)
    parser.add_argument("--val_coco", type=str, default=None)
    parser.add_argument("--min_size", type=int, default=800)
    parser.add_argument("--max_size", type=int, default=1333)
    # Shared training args
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    if args.arch == "yolo":
        train_yolo(args)
    else:
        if not args.train_coco or not args.val_coco:
            parser.error("--arch fasterrcnn_v2 requires --train_coco and --val_coco")
        train_fasterrcnn_v2(args)


if __name__ == "__main__":
    main()
