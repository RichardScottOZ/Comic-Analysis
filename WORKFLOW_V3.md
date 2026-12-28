# Comic-Analysis v3 — Validated Panel Dataset, Local Detector & Fixed Embeddings Runbook

**v3 Design Principle:** Decouple **Geometry** (fast local CNN detector trained on two-model consensus + Silver consensus) from **Semantics** (keep existing good Gemini 2.5 Flash-Lite text, recover failed/mismatched pages via Set-of-Marks), then retrain **bug-fixed Stage 3 & Stage 4 embeddings** (no Cluster-1 dummy fallback, no page collapse, Stage 4 Transformer wired into all task heads).

---

## Empirical 7-Model Benchmark (`#Guardian 001`, 25 Pages, `max_side=1024`)

| Role | Winner Model(s) | Empirical Cost | Key Finding |
| :--- | :--- | :---: | :--- |
| **Teacher A (Boxes)** | `thinkingmachines/inkling-2-mini` *(Open 26.4B/3.4B MoE)* | **`$0.000123/p`** (`$4.29 / 35K`) | Tightest frame-snapped boxes, 25/25 OK, `0.909` IoU vs Glimmer 1.5, correctly outputs `0` panels on author interview back-matter (`p024`) |
| **Teacher B (Boxes)** | `qwen/qwen4-35b-a3b` *(Open 35B/3B MoE)* | **`$0.000151/p`** (`$5.27 / 35K`) | 25/25 OK, `24/25` count & `0.906` IoU vs Glimmer 1.5 |
| **Gold Verifier** | `meta/muse-glimmer-1.5` *(Open 30B Dense)* | `$0.000580/p` (`$0.46 / 800`) | 0 reasoning loops; ideal 2nd/3rd opinion on 800-page Gold Eval |
| **Set-of-Marks Text** | `qwen/qwen4-35b-a3b` *(budget)* / `bytedance-seed/seed-2.0-mini` *(max visual detail)* | `$0.000182/p` (`$36 / 200K`) / `$0.000501/p` (`$100 / 200K`) | `reasoning=none` eliminates reasoning loops; `seed-2.0-mini` was the only model to spot the rope on Guardian #1 p003 |

### Critical `reasoning_effort` & Mode Compatibility Matrix (Measured!)

| Model | `boxes_resize` (`reasoning=none`) | `boxes_resize` (`reasoning=low`) | `integrated_resize` (`reasoning=low`) | `som_text` (`reasoning=none`) |
| :--- | :--- | :--- | :--- | :--- |
| **`thinkingmachines/inkling-2-mini`** | *(not needed)* | **BEST** (`98.95%` clean over 17.8K hard pages, `$0.000149/p`) | *(untested)* | **OK** (`$0.000263/p`, long rich descriptions) |
| **`qwen/qwen4-35b-a3b`** | **DEGRADED** *(merged boxes on `1024`, scrambled `768`)* | **GREAT** (`25/25` OK, `0.906` IoU, `$0.000151/p`) | **AVOID** *(4/25 = 16% hit 6,144-tok reasoning loops!)* | **BEST BUDGET** (`$0.000182–$0.000240/p`, 0 loops) |
| **`bytedance-seed/seed-2.0-mini`** | *(not tested)* | OK (`25/25`, weaker `0.773` IoU, `$0.000387/p`) | *(not tested)* | **BEST DETAIL** (`$0.000501/p` — only model to spot the rope on Guardian p003!) |
| **`meta/muse-glimmer-1.5`** | **API ERROR** *(rejects `none`)* | **GREAT** (`25/25`, 0 loops, `$0.000580/p`) | **OK** (`25/25`, 0 loops, `$0.002125/p`) | **API ERROR** *(rejects `reasoning=none`; use `low` or omit)* |
| **`meta/muse-ember-1.1`** | **API ERROR** *(rejects `none`)* | Mediocre (`24/25`, 1 loop on p003, `$0.000328/p`) | *(avoid)* | **API ERROR** *(rejects `reasoning=none`)* |
| **`subquadratic/subq-savant-1.5`** | **API ERROR** *(rejects `none`)* | **AVOID** (`20/25`, 5 loops, `0.653` IoU) | *(avoid)* | **API ERROR** *(rejects `reasoning=none`)* |
| **`particle-ai/particle-1`** | *(not tested)* | Mediocre (`23/25`, 2 loops, `0.802` IoU) | *(avoid)* | OK (`$0.000492/p`, called rope a *"sword"*) |
| **`google/gemma-4-26b-a4b-it`** | *(poor boxes — 598-tok compression)* | *(poor boxes)* | *(poor boxes)* | **OK** (`$0.000319/p`, 0 loops) |
| **`google/gemini-2.5-flash-lite`** | *(poor boxes — 562-tok compression)* | *(poor boxes)* | *(poor boxes)* | **OK** (`$0.000578/p`, 0 loops) |

**Rule of thumb:**
- **Need panel boxes (`boxes_resize`)?** Always use **`--reasoning_effort low`** with `inkling-2-mini` or `qwen4-35b-a3b` (`max_side=1024`). Never use `reasoning=none` for Qwen4 box regression.
- **Boxes already drawn (`som_text`)?** Use **`--reasoning_effort none`** with `qwen4-35b-a3b`, `inkling-2-mini`, or `seed-2.0-mini` — zero reasoning loops and 3–6× cheaper. (Do **not** pass `--reasoning_effort none` to Meta Muse or SubQ endpoints.)

---

## Step-by-Step Windows One-Liners

### Step 1 — Mine Free Tier-1 Silver Consensus + Split Lists (`$0`, ~1–2h on USB HDD)
Generates `gold_eval_candidates.csv` (800 held-out series), `hard_teacher_queue.csv` (35K hard pages), and 25K strict `IoU >= 0.80` multi-panel Silver Consensus pages.

```bat
python src/tools/build_validated_panel_dataset.py --comparison_csv documentation/plots/vlm_vs_rcnn_comparison.csv --manifest manifests/master_manifest_20251229.csv --output_dir data/validated_panel_dataset_v1 --min_iou 0.80 --max_per_series 25 --silver_limit 25000 --workers 2
```

### Step 2 — Run Both Open-Weight Box Teachers on Hard Pages (`~$9.50` total, resumable)
*(Tip: test with `--limit 200` first for a 1-minute `$0.05` check before removing `--limit`.)*

```bat
python src/tools/batch_qwen_boxes_teacher.py --queue_csv data/validated_panel_dataset_v1/hard_teacher_queue.csv --manifest manifests/master_manifest_20251229.csv --output_dir data/validated_panel_dataset_v1/hard_teacher_inkling --model thinkingmachines/inkling-2-mini --workers 8 --max_cost_usd 6.00
```

```bat
python src/tools/batch_qwen_boxes_teacher.py --queue_csv data/validated_panel_dataset_v1/hard_teacher_queue.csv --manifest manifests/master_manifest_20251229.csv --output_dir data/validated_panel_dataset_v1/hard_teacher_qwen4 --model qwen/qwen4-35b-a3b --workers 8 --max_cost_usd 7.00
```

*(Optional — Pre-label your 800-page Gold Eval set for `~$0.10` with Inkling:)*
```bat
python src/tools/batch_qwen_boxes_teacher.py --queue_csv data/validated_panel_dataset_v1/gold_eval_candidates.csv --manifest manifests/master_manifest_20251229.csv --output_dir data/validated_panel_dataset_v1/gold_prelabels_inkling --model thinkingmachines/inkling-2-mini --workers 6 --max_cost_usd 0.50
```

### Step 3 — Merge Two-Teacher Consensus (`IoU >= 0.85`) + Silver Consensus (`$0`, <1 min)
Keeps only hard pages where Inkling-2-Mini and Qwen4 agree at `IoU >= 0.85`, merges with Silver Consensus, and writes `combined_train.parquet` + `combined_train_coco.json`.

```bat
python src/tools/merge_two_teachers_consensus.py --teacher_a data/validated_panel_dataset_v1/hard_teacher_inkling/teacher_results.jsonl --teacher_b data/validated_panel_dataset_v1/hard_teacher_qwen4/teacher_results.jsonl --silver_parquet data/validated_panel_dataset_v1/silver_consensus_train.parquet --output_dir data/validated_panel_dataset_v1 --min_iou 0.85 --prefer a
```

### Step 4 — Train Fast Local Panel Detector (Overnight on RTX 4090, `$0`)
Trains **YOLO11m** (or warm-start with `--weights C:\Users\Richard\OneDrive\GIT\CoMix\benchmarks\weights\yolov8\yolov8x-mix.v2.pt`) using aspect-ratio-preserving letterbox (`rect=True`, `flipud=0.0`).

```bat
python src/tools/train_panel_detector.py --arch yolo --weights yolo11m.pt --train_parquet data/validated_panel_dataset_v1/combined_train.parquet --val_parquet data/validated_panel_dataset_v1/silver_consensus_val.parquet --work_dir runs/panel_yolo11m --imgsz 960 --epochs 25 --batch 16
```

*(Alternative: Aspect-ratio-preserving Faster R-CNN ResNet50-FPN-v2:)*
```bat
python src/tools/train_panel_detector.py --arch fasterrcnn_v2 --train_coco data/validated_panel_dataset_v1/combined_train_coco.json --val_coco data/validated_panel_dataset_v1/silver_consensus_val_coco.json --work_dir runs/panel_frcnn_v2 --epochs 12 --batch 4 --lr 2e-4
```

### Step 5 — Run Trained `YOLO11m` on All 1.2M Pages & Reconcile Existing Gemini Cache (`$0`, ~3–4h local)
Reuses ~70–80% of your existing `E:\vlm_cache` Gemini descriptions verbatim (swapping in crisp `YOLO11m` boxes + preserving R-CNN character/face/text boxes!) into `E:\vlm_cache_v3`, and queues **only** failed/unmatched pages (~200K) into `som_recovery_queue.jsonl`.

```bat
python src/tools/batch_yolo_reconcile_v3.py --weights runs/panel_yolo11m/train/weights/best.pt --manifest manifests/master_manifest_20251229.csv --pss_labels pss_labels_v1.json --vlm_cache E:/vlm_cache --rcnn_root E:/Comic_Analysis_Results_v2/stage3_json --output_vlm_v3 E:/vlm_cache_v3 --recovery_queue data/validated_panel_dataset_v1/som_recovery_queue.jsonl --batch 32 --imgsz 960
```

### Step 6 — Set-of-Marks Semantic Recovery on Unmatched Pages Only (`~$42` Qwen4 / `~$100` Seed 2.0 Mini)
Draws numbered red `YOLO11m` boxes (`1..N`) onto `1024px` images and writes recovered JSONs directly into `E:\vlm_cache_v3` so Stage 3 reads one unified, 100%-clean v3 cache.

```bat
python src/tools/batch_som_recovery_v3.py --queue_jsonl data/validated_panel_dataset_v1/som_recovery_queue.jsonl --output_vlm_v3 E:/vlm_cache_v3 --model qwen/qwen4-35b-a3b --workers 8 --max_cost_usd 50.0
```

*(For maximum visual detail — e.g. catching fine details like the Guardian p003 rope — swap `--model bytedance-seed/seed-2.0-mini --max_cost_usd 110.0`.)*

### Step 7 — Stage 3 & Stage 4 Embedding Retrain (Fixed Pipeline)
Point `--vlm_cache_dir E:/vlm_cache_v3` directly into the bug-fixed Stage 3 & Stage 4 scripts:
- **Stage 3** (`src/version2/train_stage3_vlm.py`): defaults to symmetric `I↔T` alignment (`1.0`), low page-collapse weights (`0.1 / 0.1`), `LetterboxSquare`, schema-agnostic text (`speakers` + `text_content` seamlessly mixing reused Gemini + SoM pages!), and zero dummy-panel Cluster-1 poisoning.
- **Stage 4** (`src/version2/train_stage4.py`): routes all 4 active tasks through `sequence_transformer`, uses cross-page hard negatives + adjacent-panel InfoNCE, and automatically applies a book-level 95/5 split if train == val metadata.
- **Verify tests anytime:**
```bat
set KMP_DUPLICATE_LIB_OK=TRUE && pytest -v src/tests/test_stage3_stage4_and_dataset_fixes.py
```
