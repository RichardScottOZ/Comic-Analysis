"""
Unit tests verifying all Stage 3, Stage 4, VLM resize/SoM, Hungarian consensus,
and panel detector evaluation fixes. Runs completely offline on synthetic data.
"""

import os
import sys
import json
import base64
import io
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "version2"))
sys.path.insert(0, str(REPO_ROOT / "src" / "tools"))

from stage3_panel_features_framework import AdaptiveFusion
from stage3_dataset_vlm import Stage3PanelDatasetVLM, LetterboxSquare
from train_stage3_vlm import Stage3TrainingObjectives
from stage4_sequence_modeling_framework import Stage4SequenceModel
from stage4_dataset import Stage4SequenceDataset, split_metadata_by_book, extract_book_id
from train_stage4 import _compute_stage4_batch_losses, contrastive_panel_loss
from batch_comic_analysis_vlm import encode_image_to_data_uri, draw_set_of_marks_image
from build_validated_panel_dataset import (
    hungarian_align_boxes,
    passes_geometric_sanity,
    fuse_consensus_boxes,
    build_stratified_splits,
    extract_series_id,
)
from train_panel_detector import evaluate_coco_predictions
from batch_qwen_boxes_teacher import (
    parse_boxes_from_response,
    export_teacher_records,
    resolve_image_path,
    _normalize_key,
)
from merge_two_teachers_consensus import merge_two_teachers
from batch_yolo_reconcile_v3 import (
    sort_boxes_reading_order,
    reconcile_page_with_yolo,
)
from batch_som_recovery_v3 import bind_som_response_to_boxes


# ---------------------------------------------------------------------------
# Stage 3 Tests
# ---------------------------------------------------------------------------

def test_adaptive_fusion_strictly_masks_missing_and_empty_modalities():
    torch.manual_seed(0)
    fusion = AdaptiveFusion(dim=32, use_modality_indicators=True)
    v = torch.randn(3, 32)
    t1 = torch.randn(3, 32)
    t2 = torch.randn(3, 32) * 100.0  # huge perturbation on masked-out text
    c = torch.randn(3, 32)

    # Row 0: [1, 0, 1] (no text) -> changing t must have ZERO effect
    # Row 1: [0, 0, 0] (dummy/invalid) -> output must be strictly zeros
    # Row 2: [1, 1, 1] (all present) -> non-zero & finite
    mask = torch.tensor([[1.0, 0.0, 1.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    out1 = fusion(v, t1, c, mask)
    out2 = fusion(v, t2, c, mask)

    assert torch.allclose(out1[0], out2[0], atol=1e-6), "Missing text leaked into AdaptiveFusion!"
    assert torch.allclose(out1[1], torch.zeros(32), atol=1e-6), "All-zero mask did not zero output!"
    assert torch.isfinite(out1).all()


def test_stage3_schema_agnostic_text_and_string_box_resilience(tmp_path):
    # Legacy schema (E:\vlm_cache)
    legacy_panel = {
        "panel_number": "1",
        "description": "A hero swings across rooftops.",
        "text_content": [{"text": "HOLD ON!"}],
        "characters": ["Guardian"],
    }
    legacy_txt = Stage3PanelDatasetVLM._panel_text(legacy_panel)
    assert "hero swings" in legacy_txt
    assert "HOLD ON!" in legacy_txt
    assert "Guardian" in legacy_txt

    # New integrated prompt schema (batch_comic_analysis_vlm.py)
    integrated_panel = {
        "panel_number": "2a",
        "caption": "Rooftop standoff",
        "description": "Two figures face off in the rain.",
        "speakers": [{"character": "Marik", "dialogue": "We have no air left!", "speech_type": "dialogue"}],
        "actions": ["drawing weapon"],
    }
    int_txt = Stage3PanelDatasetVLM._panel_text(integrated_panel)
    assert "Rooftop standoff" in int_txt
    assert "Marik: We have no air left!" in int_txt
    assert "drawing weapon" in int_txt

    # Compositional features: handles string box/panel_number & populates dims 3,4 (w_norm, h_norm)
    feats = Stage3PanelDatasetVLM._compute_comp_features(["100", "200", "600", "700"], "2a", 16)
    assert feats.shape == (7,)
    assert np.isclose(feats[3], 0.5) and np.isclose(feats[4], 0.5)
    assert np.all(np.isfinite(feats))


def test_letterbox_square_preserves_aspect_ratio():
    img = Image.new("RGB", (400, 100), color=(255, 0, 0))
    sq = LetterboxSquare()(img)
    assert sq.size == (400, 400)
    # Center pixel is red, top border padding is black
    assert sq.getpixel((200, 200)) == (255, 0, 0)
    assert sq.getpixel((200, 10)) == (0, 0, 0)


def test_stage3_failed_page_produces_zero_panels_not_fake_valid_panel(tmp_path):
    # Create a real dummy image and a summary_only failed VLM JSON
    img_path = tmp_path / "page1.jpg"
    Image.new("RGB", (200, 300), color=(120, 120, 120)).save(img_path)
    cache_dir = tmp_path / "vlm_cache"
    cache_dir.mkdir()
    (cache_dir / "bookA_p001.json").write_text(json.dumps({"overall_summary": "Only summary", "panels": []}))
    pss_path = tmp_path / "pss.json"
    pss_path.write_text(json.dumps({"bookA_p001": "narrative"}))

    # Avoid downloading tokenizer over network by subclassing minimal __init__ check via _load_page_data + dummy tokenizer
    ds = Stage3PanelDatasetVLM.__new__(Stage3PanelDatasetVLM)
    ds.image_size = 64
    ds.max_text_length = 32
    ds.max_panels_per_page = 8
    ds.samples = [{"canonical_id": "bookA_p001", "json_path": str(cache_dir / "bookA_p001.json"), "image_path": str(img_path)}]

    item = ds[0]
    assert item["metadata"]["num_panels"] == 0
    assert item["panel_mask"].sum().item() == 0
    assert item["modality_mask"].sum().item() == 0


def test_stage3_symmetric_modality_alignment_loss():
    class TinyDummyExtractor(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.v = torch.nn.Linear(3 * 16 * 16, 32)
            self.t = torch.nn.Linear(8, 32)
        def encode_image_only(self, x):
            return self.v(x.reshape(x.shape[0], -1))
        def encode_text_only(self, ids, mask):
            return self.t(ids.float())

    model = TinyDummyExtractor()
    obj = Stage3TrainingObjectives(feature_dim=32, temperature=0.1)
    batch = {
        "images": torch.randn(2, 4, 3, 16, 16),
        "input_ids": torch.randn(2, 4, 8),
        "attention_mask": torch.ones(2, 4, 8),
        "panel_mask": torch.tensor([[True, True, False, False], [True, True, True, False]]),
        "modality_mask": torch.ones(2, 4, 3),
    }
    loss = obj.modality_alignment_loss(model, batch)
    assert torch.isfinite(loss) and loss.item() > 0
    loss.backward()
    assert model.v.weight.grad is not None and model.t.weight.grad is not None


# ---------------------------------------------------------------------------
# Stage 4 Tests
# ---------------------------------------------------------------------------

def test_stage4_transformer_receives_gradients_from_every_task():
    """Verifies the critical Stage 4 bug fix: task heads MUST route through sequence_transformer."""
    torch.manual_seed(42)
    D = 32
    args = type("Args", (), {"temperature": 0.1, "contrastive_weight": 0.0, "reading_order_weight": 0.5})()

    for task_type in ("panel_picking", "visual_closure", "text_closure", "reading_order"):
        model = Stage4SequenceModel(d_model=D, nhead=4, num_layers=2, dim_feedforward=64, max_panels=8)
        embs = torch.randn(1, 8, D)
        mask = torch.tensor([[1, 1, 1, 1, 1, 0, 0, 0]], dtype=torch.float32)

        if task_type == "panel_picking":
            td = {
                "mask_position": 2,
                "num_panels": 5,
                "candidates": np.random.randn(5, D).astype(np.float32),
                "correct_idx": 1,
            }
        elif task_type in ("visual_closure", "text_closure"):
            td = {
                "split_position": 3,
                "preceding_panels": np.random.randn(3, D).astype(np.float32),
                "candidates": np.random.randn(5, D).astype(np.float32),
                "correct_idx": 0,
            }
        else:
            adj = np.zeros((5, 5), dtype=np.int64)
            for k in range(4):
                adj[k, k + 1] = 1
            td = {
                "shuffled_panels": np.random.randn(5, D).astype(np.float32),
                "adjacency_matrix": adj,
            }

        batch = {
            "panel_embeddings": embs,
            "panel_mask": mask,
            "task_types": [task_type],
            "task_data": [td],
        }
        loss, _, _ = _compute_stage4_batch_losses(model, batch, torch.device("cpu"), args)
        loss.backward()

        transformer_grad_norm = sum(
            p.grad.abs().sum().item()
            for p in model.sequence_transformer.transformer_encoder.parameters()
            if p.grad is not None
        )
        assert transformer_grad_norm > 0.0, f"Stage 4 transformer got ZERO gradient on task={task_type}!"


def test_stage4_book_level_split_zero_leakage():
    meta = [
        {"canonical_id": f"Book{b}/page_{p:03d}", "num_panels": 5, "sequence_index": b * 10 + p}
        for b in range(20)
        for p in range(5)
    ]
    tr, va = split_metadata_by_book(meta, val_ratio=0.1, seed=7)
    tr_books = {extract_book_id(x["canonical_id"]) for x in tr}
    va_books = {extract_book_id(x["canonical_id"]) for x in va}
    assert len(tr_books) > 0 and len(va_books) > 0
    assert tr_books.isdisjoint(va_books), "Book leaked across train and val!"


# ---------------------------------------------------------------------------
# VLM Resize, Set-of-Marks, Hungarian Consensus & COCO Eval Tests
# ---------------------------------------------------------------------------

def test_vlm_resize_and_set_of_marks_encoding(tmp_path):
    raw_path = tmp_path / "highres_page.png"
    Image.new("RGB", (1988, 3056), color=(240, 240, 240)).save(raw_path)

    uri_resized = encode_image_to_data_uri(str(raw_path), max_side=1024, jpeg_quality=85)
    assert uri_resized.startswith("data:image/jpeg;base64,")
    decoded = Image.open(io.BytesIO(base64.b64decode(uri_resized.split(",", 1)[1])))
    assert max(decoded.size) == 1024
    # Aspect ratio preserved (~666x1024)
    assert abs(decoded.size[0] / decoded.size[1] - 1988 / 3056) < 0.01

    som_uri, (ow, oh) = draw_set_of_marks_image(
        str(raw_path),
        boxes_norm_1000=[[50, 50, 450, 480], [500, 50, 950, 950]],
        max_side=1024,
    )
    assert max(ow, oh) == 1024
    assert som_uri.startswith("data:image/jpeg;base64,")


def test_hungarian_consensus_and_stratified_splits():
    rcnn = [[10, 10, 400, 400], [450, 10, 400, 400]]
    vlm = [[455, 12, 395, 398], [12, 12, 396, 398]]  # swapped order!
    matched, ur, uv = hungarian_align_boxes(rcnn, vlm, min_iou=0.80)
    assert len(matched) == 2 and not ur and not uv
    assert all(m[2] > 0.9 for m in matched)

    fused = fuse_consensus_boxes(rcnn, vlm, matched, strategy="rcnn")
    ok, reason = passes_geometric_sanity(fused, page_w=1000, page_h=1500)
    assert ok and reason == "ok"

    # Reject near-duplicate overlapping boxes
    ok_dup, reason_dup = passes_geometric_sanity([[10, 10, 400, 400], [15, 15, 395, 395]], 1000, 1500)
    assert not ok_dup and reason_dup == "near_duplicate_overlap"

    # Series-disjoint stratified splits
    rows = []
    for s in range(40):
        for p in range(6):
            rows.append({
                "vlm_canonical_id": f"Series_{s:02d}/p{p:03d}",
                "rcnn_canonical_id": f"Series_{s:02d}/p{p:03d}",
                "cluster_id": [0, 1, 6, 7, 2, 3][p],
                "vlm_panel_count": [5, 1, 9, 1, 4, 6][p],
                "rcnn_panel_count": [5, 6, 5, 6, 7, 6][p],
            })
    df = pd.DataFrame(rows)
    gold_df, hard_df, gold_series = build_stratified_splits(df, gold_target=40, hard_teacher_target=100, gold_series_ratio=0.25)
    assert set(gold_df["series_id"]).isdisjoint(set(hard_df["series_id"])), "Gold eval series leaked into hard teacher!"


def test_coco_panel_evaluator_perfect_and_imperfect():
    gt = {
        1: [[0, 0, 100, 100], [120, 0, 100, 100]],
        2: [[10, 10, 200, 300]],
    }
    perfect_preds = {
        1: [(0.99, [0, 0, 100, 100]), (0.95, [120, 0, 100, 100])],
        2: [(0.98, [10, 10, 200, 300])],
    }
    res_perf = evaluate_coco_predictions(gt, perfect_preds)
    assert res_perf["AP50"] == 1.0 and res_perf["mAP50_95"] == 1.0 and res_perf["exact_count_acc"] == 1.0

    noisy_preds = {
        1: [(0.90, [0, 0, 100, 100])],  # missed 1 panel
        2: [(0.90, [10, 10, 200, 300]), (0.80, [300, 300, 50, 50])],  # 1 FP
    }
    res_noisy = evaluate_coco_predictions(gt, noisy_preds)
    assert res_noisy["exact_count_acc"] == 0.0
    assert 0.0 < res_noisy["AP50"] < 1.0


def test_batch_qwen_teacher_parse_export_and_silver_merge(tmp_path):
    # Parse both dict and wrapped response payloads
    resp = {"panels": [{"panel_number": 1, "box_2d": [50, 50, 450, 480]}, {"panel_number": 2, "box_2d": [500, 50, 950, 950]}]}
    boxes = parse_boxes_from_response(resp, width=1000, height=1500)
    assert len(boxes) == 2
    assert np.isclose(boxes[0][0], 50.0) and np.isclose(boxes[0][2], 430.0)

    # Normalized fallback path lookup
    exact = {"CalibreComics_extracted/BookA/p001.jpg": "E:/BookA/p001.jpg"}
    norm = {_normalize_key("CalibreComics_extracted/BookA/p001.jpg"): "E:/BookA/p001.jpg"}
    assert resolve_image_path("BookA/p001", "", exact, norm) == "E:/BookA/p001.jpg"

    # Export JSONL + merge with Silver parquet (filters out bad/failed rows)
    jsonl_path = tmp_path / "teacher_results.jsonl"
    recs = [
        {"canonical_id": "BookT/p001", "series_id": "bookt", "image_path": "E:/BookT/p001.jpg", "width": 1000, "height": 1500, "model": "qwen4", "status": "success", "boxes_xywh": boxes},
        {"canonical_id": "BookT/p002", "series_id": "bookt", "image_path": "E:/BookT/p002.jpg", "width": 1000, "height": 1500, "model": "qwen4", "status": "error", "boxes_xywh": []},
    ]
    jsonl_path.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")

    silver_pq = tmp_path / "silver.parquet"
    pd.DataFrame([{
        "canonical_id": "BookS/p001", "series_id": "books", "image_path": "E:/BookS/p001.jpg",
        "width": 1000, "height": 1500, "num_panels": 1, "min_iou": 0.9, "mean_iou": 0.9,
        "yolo_labels": "0 0.5 0.5 0.8 0.8",
    }]).to_parquet(silver_pq, index=False)

    stats = export_teacher_records(jsonl_path, tmp_path, merge_silver_parquet=str(silver_pq))
    assert stats["kept"] == 1 and stats["rejected"] == 1 and stats["merged_train_rows"] == 2
    assert (tmp_path / "teacher_boxes_coco.json").is_file()
    assert (tmp_path / "combined_train.parquet").is_file()


def test_merge_two_teachers_consensus_filters_disagreements_and_merges_silver(tmp_path):
    # Page 1: Inkling & Qwen4 agree closely (IoU > 0.90) -> KEEP
    # Page 2: Count mismatch (2 vs 3) -> REJECT to teacher_disagreements.csv
    # Page 3: Both output 0 panels (interview page) -> SKIP cleanly
    ja = tmp_path / "a.jsonl"
    jb = tmp_path / "b.jsonl"
    rec_a = [
        {"canonical_id": "S1/p001", "series_id": "s1", "image_path": "E:/S1/p001.jpg", "width": 1000, "height": 1500, "status": "success", "num_panels": 2, "boxes_xywh": [[50, 50, 400, 500], [500, 50, 400, 500]]},
        {"canonical_id": "S1/p002", "series_id": "s1", "image_path": "E:/S1/p002.jpg", "width": 1000, "height": 1500, "status": "success", "num_panels": 2, "boxes_xywh": [[50, 50, 400, 500], [500, 50, 400, 500]]},
        {"canonical_id": "S1/p024", "series_id": "s1", "image_path": "E:/S1/p024.jpg", "width": 1000, "height": 1500, "status": "success", "num_panels": 0, "boxes_xywh": []},
    ]
    rec_b = [
        {"canonical_id": "S1/p001", "series_id": "s1", "image_path": "E:/S1/p001.jpg", "width": 1000, "height": 1500, "status": "success", "num_panels": 2, "boxes_xywh": [[55, 52, 395, 496], [498, 52, 402, 496]]},
        {"canonical_id": "S1/p002", "series_id": "s1", "image_path": "E:/S1/p002.jpg", "width": 1000, "height": 1500, "status": "success", "num_panels": 3, "boxes_xywh": [[50, 50, 300, 500], [360, 50, 300, 500], [670, 50, 280, 500]]},
        {"canonical_id": "S1/p024", "series_id": "s1", "image_path": "E:/S1/p024.jpg", "width": 1000, "height": 1500, "status": "success", "num_panels": 0, "boxes_xywh": []},
    ]
    ja.write_text("\n".join(json.dumps(r) for r in rec_a) + "\n", encoding="utf-8")
    jb.write_text("\n".join(json.dumps(r) for r in rec_b) + "\n", encoding="utf-8")

    silver_pq = tmp_path / "silver.parquet"
    pd.DataFrame([{
        "canonical_id": "S2/p001", "series_id": "s2", "image_path": "E:/S2/p001.jpg",
        "width": 1000, "height": 1500, "num_panels": 1, "min_iou": 0.9, "mean_iou": 0.9,
        "yolo_labels": "0 0.5 0.5 0.8 0.8",
    }]).to_parquet(silver_pq, index=False)

    out_dir = tmp_path / "out"
    stats = merge_two_teachers(ja, jb, out_dir, silver_parquet=silver_pq, min_iou=0.85, prefer="a")
    assert stats["agreed_kept"] == 1
    assert stats["disagreed_or_rejected"] == 1
    assert stats["combined_train_rows"] == 2
    assert (out_dir / "combined_train.parquet").is_file()
    assert (out_dir / "combined_train_coco.json").is_file()
    assert (out_dir / "teacher_disagreements.csv").is_file()


def test_step5_yolo_reconciliation_reuses_matched_gemini_and_queues_mismatched():
    # Reading order: two top panels + one bottom wide panel (fed out of order)
    yolo_boxes = [
        [50, 520, 900, 420],   # bottom panel
        [520, 50, 420, 420],   # top-right
        [50, 50, 420, 420],    # top-left
    ]
    ordered = sort_boxes_reading_order(yolo_boxes, page_h=1000.0)
    assert ordered[0][0] == 50 and ordered[0][1] == 50
    assert ordered[1][0] == 520 and ordered[1][1] == 50
    assert ordered[2][1] == 520

    # Existing Gemini cache with slightly looser boxes + dialogue -> MUST reuse for $0!
    gemini_good = {
        "overall_summary": "Hero leaps across rooftops.",
        "panels": [
            {"panel_number": 1, "box_2d": [45, 45, 475, 475], "description": "Top left panel", "text_content": [{"text": "GO!"}]},
            {"panel_number": 2, "box_2d": [45, 515, 475, 945], "description": "Top right panel"},
            {"panel_number": 3, "box_2d": [515, 45, 945, 955], "description": "Wide bottom panel"},
        ],
    }
    rcnn_data = {"detections": [{"label": "face", "box_xyxy": [100, 100, 200, 200]}]}
    dec, payload = reconcile_page_with_yolo("Book/p001", "E:/Book/p001.jpg", 1000, 1000, yolo_boxes, gemini_good, rcnn_data, min_iou=0.55)
    assert dec == "reused_gemini"
    assert payload["v3_source"] == "reused_gemini_with_yolo_boxes"
    assert len(payload["panels"]) == 3
    assert payload["panels"][0]["description"] == "Top left panel"
    assert payload["panels"][0]["box_2d"] == [50, 50, 470, 470]
    assert len(payload["panels"][0]["rcnn_faces"]) == 1

    # Failed Gemini cache (0 panels / summary_only) -> MUST queue for Set-of-Marks!
    gemini_failed = {"overall_summary": "Only summary", "panels": []}
    dec2, qrec = reconcile_page_with_yolo("Book/p002", "E:/Book/p002.jpg", 1000, 1000, yolo_boxes, gemini_failed)
    assert dec2 == "needs_som_recovery"
    assert qrec["num_panels"] == 3 and len(qrec["yolo_boxes_norm_1000"]) == 3


def test_step6_som_recovery_binds_numbered_panels_to_exact_yolo_boxes():
    qrec = {
        "canonical_id": "Book/p002",
        "width": 1000,
        "height": 1500,
        "yolo_boxes_norm_1000": [[40, 50, 480, 950], [500, 50, 960, 950]],
        "rcnn_attached": [{"rcnn_faces": [[100, 100, 50, 50]]}, {}],
        "reason": "vlm_empty_or_summary_only",
    }
    # Simulate VLM returning numbered panels out of order
    resp = {
        "overall_summary": "Two-panel dramatic confrontation.",
        "panels": [
            {"panel_number": 2, "caption": "Reply", "description": "Villain laughs", "speakers": [{"character": "V", "dialogue": "Never!"}]},
            {"panel_number": 1, "caption": "Challenge", "description": "Hero points", "speakers": [{"character": "H", "dialogue": "Stop!"}]},
        ],
    }
    bound = bind_som_response_to_boxes(qrec, resp, "qwen/qwen4-35b-a3b", {"cost": 0.0002})
    assert bound is not None
    assert bound["v3_source"] == "som_recovery"
    assert bound["panels"][0]["panel_number"] == 1
    assert bound["panels"][0]["box_2d"] == [40, 50, 480, 950]
    assert bound["panels"][0]["description"] == "Hero points"
    assert bound["panels"][0]["rcnn_faces"] == [[100, 100, 50, 50]]
    assert bound["panels"][1]["panel_number"] == 2
    assert bound["panels"][1]["box_2d"] == [500, 50, 960, 950]
    assert bound["panels"][1]["description"] == "Villain laughs"
