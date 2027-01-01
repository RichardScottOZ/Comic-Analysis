# Comic-Analysis v4 — Clean Panel Geometry, Set-of-Marks VLM & Next-Gen Embeddings

**Clean V4 Design Principle:** Instead of patching noisy v2 Gemini cache files (a 100-page corpus dry-run showed old `E:\vlm_cache` matched our new `YOLO11m v3` panel count on only **45%** of pages and achieved clean `min_iou >= 0.55` on only **23%**), Clean V4 runs a single, 100%-consistent pipeline across all **968,843** PSS narrative pages:

1. **Geometry (`$0`, local RTX 4090):** `YOLO11m v3` trained on **40,652** two-teacher + Silver consensus pages.
2. **Semantics (`~$600–$621`, AWS Lambda/Lithops → OpenRouter):** Set-of-Marks (`1..N` red boxes drawn onto `1024px` pages) with `bytedance-seed/seed-2.0-mini`.
3. **Embeddings (Stage 3 & Stage 4):** Upgraded from `all-MiniLM-L6-v2` + `siglip-base-patch16-224` based on controlled A/B benchmarks on real V4 panels (detailed below).

---

## 1. Local Panel Detector (`YOLO11m v3`)

### Training Data (`$12.93` Total Two-Teacher Distillation)
- **Teacher A (`thinkingmachines/inkling-2-mini`):** `35,000 / 35,000` hard pages (`34,664` kept, `$5.93`).
- **Teacher B (`qwen/qwen4-35b-a3b`):** `34,802 / 35,000` hard pages (`34,383` kept, `$7.002`).
- **Two-Teacher Consensus (`min_iou >= 0.85`):** `19,123` ultra-clean hard pages + `21,529` Silver Consensus = **`40,652` validated training pages** (`combined_train.parquet`) + `1,210` series-disjoint Silver Val pages (`silver_consensus_val.parquet`).

### Trained Checkpoint & Head-to-Head vs. Legacy CoMix `yolov8x-mix.v2.pt`
- **Weights:** `E:\comic_runs\panel_yolo11m_v3\train3\weights\best.pt` (`12` epochs, `imgsz=768`, `batch=8`, `workers=2`, `5.7 GB` VRAM, Epoch 12 val: `P=0.9992`, `R=0.9978`, `mAP@50=0.9950`, **`mAP@50:95=0.9409`**).
- **Optimal inference confidence:** `--conf 0.45` (`src/tools/benchmark_v3_detectors.py`, `local_test_output/v3_detector_benchmark.json`):

| Evaluation Set | Metric | Old `yolov8x-mix.v2` | **`YOLO11m v3`** | Gain |
| :--- | :--- | :---: | :---: | :---: |
| **`#Guardian 001` (25p)** | `mAP@50:95` / `MeanIoU` | `0.6780` / `0.8653` | **`0.9657`** / **`0.9695`** | **+28.8 / +10.4 pts** |
| **Unseen Silver Val (400p)** | `CountAcc` / `mAP@50:95` | `41.0%` / `0.8679` | **`97.3%`** / **`0.9160`** | **+56.3 / +4.8 pts** |
| **Unseen Hard Pages (300p, excluded from train)** | `CountAcc` / `mAP@50:95` / `MeanIoU` | `31.0%` / `0.7967` / `0.8937` | **`86.0%`** / **`0.8913`** / **`0.9350`** | **+55.0 / +9.5 / +4.1 pts** |

### Full Corpus Detection (`src/tools/batch_yolo_detect_v4.py`, `$0`, `28h 58m`)
- Scanned all `973,446` PSS narrative pages → **`968,843` valid pages** written to `data/validated_panel_dataset_v1/v4_yolo11m_boxes.jsonl` (`611 MB`), `4,602` zero-panel/degenerate skipped, only `1` I/O error (`0.0001%`).

---

## 2. Clean V4 Set-of-Marks VLM Run (`batch_som_v4_lithops.py`)

### 10-Model Live Lithops Benchmark (100 Pages Each, `us-east-1` S3→S3)
- **Undisputed #1: `bytedance-seed/seed-2.0-mini`** — `100/100` clean, `0` truncations, `0` reasoning-token burn, spotless English & Spanish OCR, **only model of all 10** to spot both the thick rope on `#Guardian 001 - p003` and the pine-straw decoy + speaker `Troy` on `3 Devils 003 - p023`.
- **Projected 968K Cost:** **`~$600–$621`** (`~$0.60–$0.64 / 1K` pages) — **2.7× cheaper** than `gemini-3.1-flash-lite` (`~$1,701`) and **4.3× cheaper** than `gemini-3.5-flash-lite` (`~$2,658`).
- **AWS Lambda Concurrency Sweet Spot:** Account `ConcurrentExecutions` limit in `us-east-1` is `1,000`. `--batch-size 500 --chunk-cooldown 10 --jitter 3` avoids Lambda async retry queue stalls and holds a steady `~36.5s / 500 pages` (`~13.7 pages/sec`, `99%+` success).
- **JSON Resilience (`3d86f8d` + `7744fc8`):** Ported `v2`'s iterative inner-quote `_repair_json` and added a 1× automatic in-Lambda retry on JSON parse failure or empty `panels`.

### Production Commands (WSL `(comicanalysis)` / Windows `(caption3)`)

**Pass 1 & Pass 2 Healer (WSL — automatically skips completed S3 keys; Pass 2 recovers the ~1% stragglers in ~12 min for `~$6`):**
```bash
python src/version2/batch_som_v4_lithops.py --boxes-jsonl data/validated_panel_dataset_v1/v4_yolo11m_boxes.jsonl --output-bucket calibrecomics-extracted --output-prefix vlm_analysis_v4 --model bytedance-seed/seed-2.0-mini --workers 200 --batch-size 500 --max-cost-usd 850.0 --chunk-cooldown 10 --jitter 3
```

**Sync V4 JSONs from S3 to Local `E:\vlm_cache_v4` (Windows single-line):**
```bat
python src/version2/sync_vlm_cache.py --boxes-jsonl data/validated_panel_dataset_v1/v4_yolo11m_boxes.jsonl --bucket calibrecomics-extracted --prefix vlm_analysis_v4 --cache-dir E:/vlm_cache_v4 --workers 64
```

---

## 3. Stage 3 & Stage 4 Embedding Benchmarks (Real V4 Data, RTX 4090 `bf16`)

We ran two controlled A/B benchmarks on real Clean V4 `seed-2.0-mini` pages + `YOLO11m v3` crops to replace the legacy Stage 3 stack (`all-MiniLM-L6-v2` + `siglip-base-patch16-224`).

### 3A. Text-Only Encoders (`1,500` V4 Pages = `7,701` Panels Across `563` Series)

| Model | Env | Dim | Speed (p/s) | Est. 5.8M | Peak VRAM | Rand Cos | Margin ↑ | Eff. Rank ↑ | Adj@5 ↑ | Desc→Dial R@1 ↑ | Desc→Dial R@5 ↑ | Desc→Dial MRR ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `all-MiniLM-L6-v2` *(legacy)* | `caption3` | 384 | 4,643 | 0.35 h | 0.6 GB | 0.183 | +0.276 | 162.7 | 0.340 | 0.279 | 0.599 | 0.421 |
| `Qwen/Qwen3-Embedding-0.6B` | `caption3` | 1024 | 28* | 57.6 h* | 33.9 GB* | 0.368 | +0.216 | 260.8 | 0.361 | 0.299 | 0.646 | 0.449 |
| **`google/embeddinggemma-300m`** | **`caption3`** | **768** | **490** | **3.3 h** | **12.7 GB** | **0.308** | **+0.238** | **283.1** | **0.426** | **0.370** | 0.699 | 0.513 |
| `google/embeddinggemma-2` *(text, no prompt)* | `st-gemma2` | 768 | 313 | 5.1 h | 19.0 GB | 0.664 | +0.112 | 219.3 | 0.404 | 0.343 | 0.737 | 0.509 |
| `google/embeddinggemma-2` *(text, `Document` prompt)* | `st-gemma2` | 768 | 354 | 4.6 h | 19.0 GB | 0.674 | +0.108 | 243.7 | 0.417 | **0.372** | **0.746** | **0.525** |

*\*At `batch=64` uncapped length, `Qwen3-0.6B` spilled past 16 GB VRAM into system RAM; smaller batches speed it up, but its quality still lost decisively to `embeddinggemma-300m` on every metric.*

**Key Text-Only Takeaways:**
- **`google/embeddinggemma-300m` is the clear text-only winner:** **+9.1 pts** Desc→Dial R@1, **+10.0 pts** Desc→Dial R@5, **+8.6 pts** Adj@5 over `all-MiniLM-L6-v2` (and beats `Qwen3-0.6B` by +6.5 to +7.1 pts everywhere), runs natively in `caption3` with **zero package upgrades**, fits inside 16 GB VRAM (`12.7 GB`), and embeds all `~5.8M` panels in **`3.3 hours`**.
- **Why `embeddinggemma-2` (text-only) has tighter cosine spread (`Rand Cos = 0.67` vs `0.31`):** Its shared multimodal hypersphere packs text vectors into a narrower cone (`margin +0.108`, `eff_rank 243.7` vs `283.1`). For a **dedicated text branch**, `embeddinggemma-300m` is faster, lighter, better-conditioned, and matches/beats `embeddinggemma-2` on text-only tasks (mirroring DeepMind's MTEB text parity: `61.36` vs `61.15`).

---

### 3B. Multimodal & Vision Encoders (`1,000` Real V4 Panel Crops, `187` Pages, `43` Multi-Page Series, `835` Dialogue Panels)

Metrics test pure zero-shot visual understanding (`Img→Desc`), **native speech-bubble OCR grounding** (`Img→Dial`), **same-page narrative continuity** (`Adj@5`), and **cross-page art-style / character identity** (`Series R@1/R@5`, masking out the entire same page so models cannot cheat via page color/background):

| Model & Mode | Params | Dim | Speed (p/s) | Est. 5.8M | Peak VRAM | Img→Desc R@1 / R@5 / MRR ↑ | Img→Dial R@1 / R@5 / MRR ↑ | Adj@5 ↑ | Cross-Page Series R@1 / R@5 ↑ | Eff. Rank ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `google/siglip-base-patch16-224` *(legacy Stage 3)* | 203M | 768 | **298.2** | **5.4 h** | **0.65 GB** | `0.446` / `0.702` / `0.566` | `0.286` / `0.440` / `0.366` | 0.405 | `0.243` / `0.497` | 157.1 |
| `google/siglip-so400m-patch14-384` *(large vision)* | 878M | 1152 | 54.8 | 29.4 h | 2.33 GB | `0.583` / `0.838` / `0.695` | `0.619` / `0.771` / `0.691` | 0.560 | **`0.353`** / **`0.623`** | 155.9 |
| **`google/embeddinggemma-2` (Image-Only)** | **439M** | **768** | 18.9* | 85.3 h* | 3.46 GB | **`0.825`** / **`0.954`** / **`0.883`** | **`0.895`** / **`0.959`** / **`0.922`** | 0.536 | `0.300` / `0.504` | 174.4 |
| **`google/embeddinggemma-2` (Joint `[Image + V4 Text]`)** | **439M** | **768** | 18.0* | 89.4 h* | 4.00 GB | *(Img→Joint: **`0.978`** / **`1.000`** / **`0.988`**)* | — | **`0.667`** | `0.288` / `0.539` | **186.8** |

*\*Measured at default `280` vision soft tokens (`batch=32`, single-threaded PIL decode, only `3.5–4.0 GB` VRAM used). EmbeddingGemma-2 natively supports lowering the vision budget to `140` or `70` soft tokens and `MRL` output truncation (`768d → 512d / 256d`) with near-lossless quality.*

**Key Multimodal Breakthroughs:**
1. **`EmbeddingGemma-2` (`439M`, `audio_config=None`) crushed `SigLIP-base-224` AND `SigLIP-so400m-384` on comic comprehension:**
   - **+37.9 pts** `Img→Desc R@1` over `SigLIP-base` (`0.825` vs `0.446`) and **+24.2 pts** over `SigLIP-so400m` (`0.583`).
   - **+60.8 pts** `Img→Dial R@1` over `SigLIP-base` (`0.895` vs `0.286`) and **+27.5 pts** over `SigLIP-so400m` (`0.619`) — **it reads comic speech bubbles directly out of raw panel pixels at 89.5% Top-1 accuracy!**
   - **Native aspect ratio:** Its `gemma4_vision` ViT uses 2D axial RoPE (no `224×224` square squashing of tall/wide comic panels).
   - **Deep multimodal fusion:** Joint `[Image + V4 Text]` hit **`Adj@5 = 0.667`** (beating every text-only and image-only encoder by **+10.7 to +26.2 pts**!) while maintaining **`97.8% R@1` / `100.0% R@5`** alignment with raw **Image-Only** queries — meaning **you can index with `[Image + V4 Text]` and query new un-captioned comics with raw panel images alone at `$0` VLM cost!**
2. **Where `SigLIP-so400m-384` still shines:** Pure **cross-page visual art-style / character identity** (`Series R@1 = 0.353`, `R@5 = 0.623` vs `0.300 / 0.504` for EmbeddingGemma-2), because `SigLIP-so400m` allocates 100% of its capacity to visual style/appearance rather than OCR/scene semantics — and it runs **3× faster** than default `280`-token EmbeddingGemma-2 (`54.8` vs `18.9 p/s`).

---

### 3C. EmbeddingGemma-2 Vision Token Budget & Batch-Size Sweep (`280` vs `140` vs `70` Soft Tokens)

Tested on the exact same `1,000` real V4 panel crops (`439M`, `audio_config=None`, RTX 4090 `bf16`) by setting `processor.image_processor.max_soft_tokens = processor.image_processor.image_seq_length = tok`:

| Soft Tokens (`seq_len`) | Batch | CPU Prep (p/s) | GPU-Only (p/s / 5.8M) | E2E Img (p/s / 5.8M / VRAM) | E2E Joint (p/s / 5.8M / VRAM) | Img→Desc R@1 / R@5 ↑ | Img→Dial R@1 / R@5 ↑ | Img Adj@5 ↑ | Joint Adj@5 ↑ | Img→Joint R@1 / R@5 ↑ | Img Series R@1 ↑ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `280` *(264)* | 32 | — | — | `18.9` / `85.3 h` / `3.5 GB` | `18.0` / `89.4 h` / `4.0 GB` | **`0.825`** / **`0.954`** | **`0.895`** / **`0.959`** | **`0.536`** | **`0.667`** | `0.978` / `1.000` | **`0.300`** |
| `280` *(264)* | 64 | 84.6 | `22.8` / `70.8 h` | `18.9` / `85.2 h` / `6.6 GB` | `13.9` / `115.8 h` / `7.7 GB` | `0.825` / `0.954` | `0.895` / `0.959` | `0.536` | `0.667` | `0.979` / `1.000` | `0.300` |
| **`140` *(130)*** | **64** | **132.1** | **`46.8` / `34.4 h`** | **`39.0` / `41.4 h` / `3.6 GB`** | **`33.8` / `47.6 h` / `5.8 GB`** | **`0.770`** / **`0.936`** | **`0.881`** / **`0.950`** | **`0.509`** | **`0.634`** | **`0.982`** / **`1.000`** | **`0.300`** |
| `140` *(130)* | 128 | 78.8 | `45.3` / `35.6 h` | `30.4` / `52.9 h` / `6.4 GB` | `9.7` / `166.6 h` / `10.8 GB` | `0.770` / `0.936` | `0.881` / `0.950` | `0.509` | `0.634` | `0.982` / `1.000` | `0.299` |
| **`70` *(64)*** | **64** | **164.4** | `35.9` / `44.9 h` | **`72.8` / `22.1 h` / `2.2 GB`** | **`59.3` / `27.2 h` / `4.9 GB`** | `0.675` / `0.889` | `0.823` / `0.919` | `0.421` | `0.609` | `0.979` / `1.000` | `0.244` |
| `70` *(64)* | 128 | 190.6 | **`103.5` / `15.6 h`** | `73.3` / `22.0 h` / `3.6 GB` | `46.3` / `34.8 h` / `9.0 GB` | `0.675` / `0.889` | `0.823` / `0.919` | `0.422` | `0.609` | `0.979` / `1.000` | `0.244` |

**Sweep Takeaways:**
- **`140` soft tokens at `batch=64` is the golden sweet spot:** **2.1×–2.4× faster** than `280` tokens (**`34–41 h`** Image-Only / **`47.6 h`** Joint for all 5.8M panels, only `3.6–5.8 GB` VRAM) while retaining **`0.881` Img→Dial R@1** (`-1.3 pts`), **`0.770` Img→Desc R@1**, **`0.634` Joint Adj@5**, **`0.982` Img→Joint R@1**, and **zero drop** in Cross-Page Series identity (`0.300`).
- **`70` soft tokens at `batch=64` is faster than `SigLIP-so400m-384` AND still crushes it:** **`22.1 h`** Image-Only (`15.6 h` GPU-only ceiling with multi-worker DataLoader) / **`27.2 h`** Joint (vs `29.4 h` for `SigLIP-so400m`), while still beating `SigLIP-so400m` by **+9.2 pts** on `Img→Desc R@1` (`0.675` vs `0.583`) and **+20.4 pts** on `Img→Dial R@1` (`0.823` vs `0.619`)!
- **Batch-size rule:** Keep `batch=64` (or `batch=32` for `280`-token Joint) and sort by text length — `batch=128` on Joint sequences (`10.8 GB` VRAM) suffers from quadratic padding bloat and drops throughput dramatically.

---

## 4. Final Clean V4 Architecture Decision (`EmbeddingGemma-2` Unified Backbone)

Because our downstream goals are **semantic panel/page search** (`search_server_stage4.py`: text, image, and multimodal queries) and **Stage 4 sequential/narrative intelligence** (Reading Order, Visual/Text Closure, Panel Picking, Dialogue Alignment — where [STAGE3_TRAINING_ADJUSTMENT.md](STAGE3_TRAINING_ADJUSTMENT.md) explicitly fought *against* generic page/art-style dominance), the decision is unanimous:

- **Adopt `google/embeddinggemma-2` (`439M`, `config_kwargs={"audio_config": None}`, `dtype=torch.bfloat16`, `max_soft_tokens=140`, `batch=64`) as the single Stage 3 panel embedding engine**, replacing **`SigLIP`**, **`ResNet50`**, and **`all-MiniLM-L6-v2` / `Qwen`** in one clean model.
- **Zero separate Stage 3 contrastive training needed:** Out of the box, Joint `[Image + V4 Text]` embeddings hit **`Adj@5 = 0.634`** (vs `0.405` SigLIP-base / `0.426` text-only `embeddinggemma-300m`), **`88.1%` native speech-bubble OCR (`Img→Dial R@1`)**, and **`98.2% R@1` / `100.0% R@5`** alignment with **Image-Only** queries — so raw un-captioned comics can be queried or embedded at inference time at `$0` VLM cost in the exact same vector space.
- **Storage & Dimension Choice:** Native **`768d` (`float16`)** (`~23.8 GB` for `968K × 16` Zarr slots) or **MRL `512d` (`float16`)** (`~15.9 GB`, `<0.2%` quality loss, drop-in match for Stage 4's default `--d_model 512`).
- **Fallback / Pure Text Jobs Only:** Keep `google/embeddinggemma-300m` in `caption3` only if you ever need a fast pure-text-only encoder without images (`3.3 h` for 5.8M panels).

---

## 5. Conda Environment Isolation Policy

**Do NOT upgrade `sentence-transformers>=6.1.0` inside `caption3`.**
A `pip --dry-run` confirmed it forces `transformers 4.57.1 → 5.27.1` (major breaking jump) alongside `huggingface-hub 2.x`. Keep environments cleanly separated:

| Conda Env | Python / PyTorch / HF Stack | Used For |
| :--- | :--- | :--- |
| **`caption3`** | PyTorch `2.6.0+cu124`, `transformers 4.57.1`, `sentence-transformers 5.1.2`, `ultralytics 8.3.86` | `YOLO11m v3`, Stage 4 training (`train_stage4.py`), `google/embeddinggemma-300m` |
| **`st-gemma2`** | Python `3.11`, PyTorch `2.14.1+cu126`, `transformers 5.27.1`, `sentence-transformers 6.3.0` | `google/embeddinggemma-2` V4 panel embedding precompute & multimodal search queries |
| **`comicanalysis` (WSL)** | Lithops `3.6.2`, `boto3` | AWS Lambda S3→S3 V4 SoM pipeline (`batch_som_v4_lithops.py`) |

---

## 6. Execution Status & Remaining Steps

*Status as of Jan 1, 2027:*
- **Pass 1 + Pass 2 + Pass 3 VLM (`seed-2.0-mini`) — DONE:** `967,909` unique pages (`$597` actual OpenRouter spend — dead-on projection!). 1,000-page uniform random audit: **`100.00%`** valid JSONs, **`100.00%`** exact `YOLO11m v3 == VLM` panel count match, **`99.92%`** description coverage, `mean = 5.08` panels/page (`~4.91M` total panels).
- **Step 2 S3 → Local Sync (`E:\vlm_cache_v4`) — DONE:** `968,843 / 968,843` synced in `1h 29m` (`181 files/sec`, `Missing: 0`, `Errors: 0`, `7.7 GB` on disk).
- **Step 3 Unified `EmbeddingGemma-2` Stage 3 Zarr — RUNNING:** Live at `31.3 panels/sec` (`~44–50 h` total, `NaN=0`, `median L2 norm = 1.0012`, `eff_rank = 207.4` verified read-only from `caption3`).

### Step 1 — Pass 1/2/3 Lithops VLM Command (Completed — WSL `(comicanalysis)`)
```bash
python src/version2/batch_som_v4_lithops.py --boxes-jsonl data/validated_panel_dataset_v1/v4_yolo11m_boxes.jsonl --output-bucket calibrecomics-extracted --output-prefix vlm_analysis_v4 --model bytedance-seed/seed-2.0-mini --workers 200 --batch-size 500 --max-cost-usd 850.0 --chunk-cooldown 10 --jitter 3
```

### Step 2 — Sync Clean V4 JSONs to `E:\vlm_cache_v4` (Completed — Windows `(caption3)`)
```bat
python src/version2/sync_vlm_cache.py --boxes-jsonl data/validated_panel_dataset_v1/v4_yolo11m_boxes.jsonl --bucket calibrecomics-extracted --prefix vlm_analysis_v4 --cache-dir E:/vlm_cache_v4 --workers 64
```

### Step 3 — Precompute Unified `EmbeddingGemma-2` Stage 3 Zarr (Running — Windows `(st-gemma2)`, `$0`)
Run `src/version2/precompute_stage3_gemma2_v4.py` (`--max_text_chars 1536` keeps `100.0%` of the 1,000-page audit's `5,077` panels intact while blocking `10K+`-char outlier padding stalls):
```bat
set KMP_DUPLICATE_LIB_OK=TRUE && python src/version2/precompute_stage3_gemma2_v4.py --boxes_jsonl data/validated_panel_dataset_v1/v4_yolo11m_boxes.jsonl --vlm_cache_dir E:/vlm_cache_v4 --output_zarr E:/v4_stage3_embeddings.zarr --output_metadata E:/v4_stage3_metadata.json --soft_tokens 140 --batch_size 64 --chunk_pages 128 --io_workers 4 --max_text_chars 1536 --resume --local_files_only
```
- **Outputs:** Resumable Zarr v2 `E:\v4_stage3_embeddings.zarr` (`panel_embeddings [967909, 16, 768]` in `float16`, `panel_masks [967909, 16]`, `panel_boxes [967909, 16, 4]`, `done_mask [967909]`) + `E:\v4_stage3_metadata.json`.
- **Runtime:** ~`44–50 h` end-to-end (`~4.91M` panels at `31.3 p/s`, `5.8 GB` VRAM, fully resumable via `--resume`).

### Step 4 — Train Clean V4 Stage 4 Sequence Transformer (`caption3`, `$0`)
Run `src/version2/train_stage4.py` directly on `E:\v4_stage3_embeddings.zarr` with book-level 95/5 split and `--d_model 768` (or `512` if using `--truncate_dim 512`), then export `E:\v4_stage4_embeddings.zarr`:
```bat
set KMP_DUPLICATE_LIB_OK=TRUE && python src/version2/train_stage4.py --train_embeddings E:/v4_stage3_embeddings.zarr --train_metadata E:/v4_stage3_metadata.json --val_embeddings E:/v4_stage3_embeddings.zarr --val_metadata E:/v4_stage3_metadata.json --d_model 768 --batch_size 64 --epochs 20 --checkpoint_dir checkpoints/stage4_v4
```
- **Architecture fix (`2902037`):** `PanelSequenceTransformer` now applies `input_norm` + scaled `pe_scale=0.25`, and `PanelPickingHead` / `ClosureHead` use residual L2-normalized cosine similarity (`-41.6%` Val Loss on 1,500-page dry run).
- **Relevant Prior Art to Consider (Dec 2026):** **GutterNet** ([gutternet.github.io](https://gutternet.github.io/), Ioannis Siglidis, *"Cloze-Minded: Comics Beyond the Gutter"*) — unifies panel ordering and cloze/picking into a single **gutter-insertion** objective (predicting which gutter slot between adjacent panels a candidate belongs in, or rejecting distractors), matching/beating fine-tuned `Qwen2.5-VL-7B` on ComicsPAP with just `20M` params. Easy candidate for an additional Stage 4 head on top of `E:\v4_stage3_embeddings.zarr`.

### Step 5 — Launch V4 Multimodal Comic Search UI (`st-gemma2`, `$0`)
Launch `src/version2/interface/search_server_v4.py` (or double-click `src/version2/interface/run_v4_search.bat`) on `http://127.0.0.1:5005` — streams the `~4.91M` panels into `~9 GB` float16 RAM and encodes Text, Image, and Multimodal queries directly with `google/embeddinggemma-2` (no extra model training required!):
```bat
set KMP_DUPLICATE_LIB_OK=TRUE && python src/version2/interface/search_server_v4.py --zarr E:/v4_stage3_embeddings.zarr --metadata E:/v4_stage3_metadata.json --vlm-cache E:/vlm_cache_v4 --soft-tokens 140 --port 5005
```
- Optional S3 cleanup: delete temporary test prefixes (`s3://calibrecomics-extracted/lm_analysis_v4/` and `vlm_analysis_v4_*_test/`).

---

## 7. Next Research Phase (V5)

Once Clean V4 Stage 3 + Stage 4 + V4 Search UI are live, see [documentation/future_work/WORKFLOW_V5_CHARACTER_GROUNDING.md](documentation/future_work/WORKFLOW_V5_CHARACTER_GROUNDING.md) for the `< $50` V5 plan (distilling local `character`/`face`/`speech_balloon` boxes via ByteDance Seed 2.0's native `<bbox>x1 y1 x2 y2</bbox>` & `<text>` grounding + sequence-aware Character Re-ID & Bubble-to-Speaker linking).
