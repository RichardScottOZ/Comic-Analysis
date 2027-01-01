# Comic-Analysis V5 — Sub-Panel Grounding, Sequence-Aware Character Re-ID & Speaker Linking

**Status:** Future Research Plan (queued after Clean V4 Stage 3 Zarr + Stage 4 retrain complete)
**Estimated API Budget:** **`~$25–$45`** total (strictly `< $100`) | **Full-Corpus Local Inference:** **`$0`** (RTX 4090)
**Theoretical Foundation:** Directly realizes the thesis in [Comic Character Reidentification.md](Comic%20Character%20Reidentification.md) (*"Beyond the Bounding Box: A Multi-Modal, Sequence-Aware Framework for Character Identification in Comic Book Narratives"*).

---

## 1. Why V5 Is Now Viable for `< $50`

In Dec 2025, static visual detectors on comics stalled around `~41.7 mAP` (Comics Datasets Framework / CoMix) because comic characters are **persistent narrative entities** subject to artist style shifts, extreme poses, and speech-bubble occlusion.

Clean V4 removes the biggest historical bottleneck — we already own:
- **`967,909` pages (`~4.91M` panels)** with `0.941 mAP@50:95` `YOLO11m v3` panel boxes (`100.0%` exact alignment).
- **Whole-page-context named speaker attribution & visual descriptions** in `E:\vlm_cache_v4` (`bytedance-seed/seed-2.0-mini`, `99.92%` description coverage, `89.7%` speaker dialogue coverage — already tracking off-panel speakers across gutters!).
- **Unified `768d` `EmbeddingGemma-2` multimodal panel vectors** (`E:\v4_stage3_embeddings.zarr`) and **bug-fixed Stage 4 sequential representations**.

What V5 adds is **sub-panel grounding inside every panel**:
1. Exact bounding boxes for **`character`**, **`face`**, and **`speech_balloon`** (plus optional **`sfx`**).
2. **Cross-page Character Re-Identification** (linking every appearance of `Spawn`, `Twitch`, `Rocket`, `Selene`, etc. across an entire issue/series — even through occlusion, flashbacks, and extreme poses).
3. **Bubble-to-Speaker Linking** (connecting each detected speech balloon box to the speaking character box inside the panel, or marking it off-panel/narration).

---

## 2. Key Technical Unlock: ByteDance Seed 2.0 Native Grounding Syntax

From the official [ByteDance-Seed/Seed2.0 Grounding Cookbook](https://github.com/ByteDance-Seed/Seed2.0/blob/master/Grounding/grounding.ipynb), `seed-2.0-mini` was specifically trained on three native spatial formats (**all normalized `0–999`, `x`-first!**):

1. **Object / Character Grounding:** `<bbox>x1 y1 x2 y2</bbox>` *(Note: our V3 box benchmark prompted Gemini-style `[ymin, xmin, ymax, xmax]`, which explains why `seed-2.0-mini` scored `0.773` IoU there — using its native `<bbox>x1 y1 x2 y2</bbox>` format unlocks its true grounding accuracy!)*
2. **Grounded OCR / Text Spotting (Section 7):**
   ```text
   OCR with Grounding in the image in the format of <text>text</text><bbox>x1 y1 x2 y2</bbox>
   ```
   Outputs exact speech-bubble bounding boxes paired with every text string — automatically matching the named dialogue strings already in `E:\vlm_cache_v4`!
3. **Visual-Prompt Exemplar Grounding (Section 5):**
   Pass **Image 1** (1 cropped character face/body exemplar) + **Image 2** (target comic page) and prompt:
   > *"Given the first image, please recognize the main character in the first image. Output all bounding boxes of this character in the second image in the format `<bbox>x1 y1 x2 y2</bbox>`."*
   Gives zero-shot cross-page character Re-ID labels for building a rock-solid Gold eval set and hard training pairs!
4. **Point / Curve Tracking (Section 6):** `<point>x y</point>` — optional for speech-balloon tail tracing (from balloon centroid to speaker mouth) and also transferable to geoscience horizon/fault tracing (`Lineament-Learning` / `geology-everything-3D`).

---

## 3. Four-Step V5 Execution Plan

### Step 0 — `$0.014` Two-Stage Mini-Pilots Completed (Jan 1, 2027)
Two CPU-only mini-pilots validated every V5 teacher & grounding mode (all side-by-side renders saved locally in `local_test_output/v5_seed2_pilot/` and `local_test_output/v5_teacher_b_bakeoff/`):

1. **3-Teacher Sub-Panel Grounding Bake-Off (`$0.00768`, 4 diverse pages, `max_tokens=4096`, `reasoning_effort="low"`):**
   - **Teacher A Winner — `qwen/qwen4-35b-a3b` (`$0.00040/p` → `$10.03 / 25K` pages, `4–6s/p`):** Undisputed #1 on **all three classes** (`character`, `face`, `speech_balloon`). Nailed `10/10` characters + `9/9` faces on *One-Star Squadron*, `15/15` balloons + Spawn's glowing eyes in pitch-black rain on *Spawn #207*, `4/4` faces + `13/13` balloons on 1986 *Uncanny X-Men*, and `9` faces on *Guardians* — **2.9× cheaper** and much better face recall than `seed-2.0-mini`.
   - **Teacher B Winner — `bytedance-seed/seed-2.0-mini` (`$0.00115/p` → `$28.66 / 25K` pages):** Strong #2 (`0.805` mean Hungarian IoU with `qwen4-35b` on `character`, catches silhouette characters cleanly). *(Use resilient tag+JSON parser so formatting variations never drop a page.)*
   - **Eliminated — `thinkingmachines/inkling-2-mini` (`$0.00037/p`):** Despite crushing outer panels in V3, its small interior `face`/`balloon` boxes visibly drift/shift (`speech_balloon` F1 only `0.11–0.13` vs `0.46–0.80` for Qwen4/Seed).
2. **Native Grounded OCR & Cross-Page Exemplar Re-ID (`$0.00607`, `seed-2.0-mini`):**
   - `<text>...</text><bbox>...</bbox>` (`$0.00048/p`): Tightly localized all 10 speech bubbles + giant SFX (`ZZZZRRRRKKKK`, `HMMMM`) on *Guardians p099*.
   - **Visual-Prompt Exemplar Re-ID (`$0.00038/p`, `3.3s`):** Given 1 woman crop from `#Guardian 001 p002`, boxed **both** her back-view walking panel and rope-pulling panel on `p003` with near-ground-truth precision, plus all 4 views (incl. profile & back view) of the blonde manager on *One-Star Squadron p006*.

### Step 1 — Two-Teacher Sub-Panel Grounding Distillation (`~$23–$39`, 15K–25K Diverse Pages)
Following the exact V3/V4 distillation playbook that lifted panel `mAP@50:95` from `0.678 → 0.966`:
- **Teacher A:** **`qwen/qwen4-35b-a3b`** (`$0.00040/p` → `$6` for 15K / `$10` for 25K) using JSON `{"label": "character"|"face"|"speech_balloon", "bbox_2d": [x1, y1, x2, y2]}`.
- **Teacher B:** **`bytedance-seed/seed-2.0-mini`** (`$0.00115/p` → `$17` for 15K / `$29` for 25K) using native `<bbox>x1 y1 x2 y2</bbox>`.
- **Consensus Filter (Recall-Aware):** Require strict per-class Hungarian `Qwen4 ∩ Seed2` agreement on **`character`** (`IoU >= 0.70`) and **`speech_balloon`** (`IoU >= 0.75`), and handle `seed-2.0-mini`'s lower face recall via either **(a) hierarchical consensus** (accept `qwen4` `face` boxes inside consensus `character` boxes) or **(b) strict page-level filtering** (keep only pages where both agree closely on all 3 classes) → ultra-clean multi-class training set + series-disjoint validation set.

### Step 2 — Train Fast Local Multi-Class `YOLO11m-v5` & Scan Corpus (`$0`, RTX 4090)
- Train one `YOLO11m` multi-class detector (`classes: [character, face, speech_balloon]`, `imgsz=768`, `rect=True`, `~12–15h` on RTX 4090).
- **Benchmark:** Evaluate head-to-head on CoMix / Comics100 / CDF against the published `41.7 mAP` ceiling and legacy CoMix Faster R-CNN.
- **Full Corpus Pass (`$0`, `~28h`):** Run across all `967,909` V4 pages → write compact `data/v5_subpanel_boxes.jsonl` (linking every `character`, `face`, and `speech_balloon` box to its parent `YOLO11m v3` panel index!).

### Step 3 — Gold Character Re-ID & Speaker-Linking Benchmark (`~$5–$10`)
- Sample ~200 held-out multi-page issues (series-disjoint from Step 1/2).
- Use **`seed-2.0-mini` Visual-Prompt Exemplar Grounding** (Section 5) + V4 named speakers (`E:\vlm_cache_v4`) to create a verified Gold evaluation set for:
  1. **Cross-Page Character Clustering / Re-ID** (`NMI`, `ARI`, `BCubed F1` across full issues)
  2. **Speaker-to-Balloon Linking** (Top-1 speaker box accuracy, plus off-panel / narration detection)
  3. **Hard-Slice Robustness** (artist style shifts, heavy speech-bubble occlusion, extreme action foreshortening)

### Step 4 — Sequence-Aware Multimodal Character Re-ID & Speaker Linker (`$0`, RTX 4090)
Directly implements Part II & Part III of [Comic Character Reidentification.md](Comic%20Character%20Reidentification.md):
- **Node Features for Every Detected `character` / `face` Crop:**
  - Visual identity vector: **`SigLIP-so400m-patch14-384`** *(scored #1 in our V4 benchmark on pure cross-page character/style identity: `Series R@1 = 0.353 / R@5 = 0.623`!)* or **`EmbeddingGemma-2` image-only**.
  - Narrative panel context: parent panel's `768d` vector from `E:\v4_stage3_embeddings.zarr` (and Stage 4 contextualized vector).
  - Spatial geometry: relative `(x, y, w, h)` inside panel + nearest speech-balloon vector.
- **Weak Supervision at Scale (Free from Clean V4!):**
  - Align `speech_balloon` boxes with V4 `speakers[].dialogue` via OCR/text-spotting → inherit V4's cross-gutter character names (`Spawn`, `Twitch`, `Rocket`, `Selene`, `Michael`) as silver entity labels across hundreds of thousands of pages!
- **Model (`Stage 5` Book-Level Entity Graph Transformer):**
  - Takes all character + balloon nodes across a full issue/chapter (10–30 pages), runs a lightweight Transformer over visual + narrative + spatial tokens, and predicts:
    1. Pairwise same-character affinity matrix (for book-level agglomerative/connected-component Re-ID)
    2. Balloon-to-character speaker link logits (plus `[OFF_PANEL]` / `[NARRATION]` sink node)
- **Baseline Comparison:** Compare zero-shot visual clustering (`SigLIP-so400m` HDBSCAN) vs. multimodal sequence-aware `Stage 5` Transformer on the Step 3 Gold benchmark + CoMix/Magi public splits.

---

## 4. Budget & Deliverable Summary

| Item | Est. Cost | Compute | Deliverable |
| :--- | :---: | :---: | :--- |
| Step 0: 50-page native `<bbox>` / `<text>` pilot | `$0.05` | 2 min | Verified prompt format & IoU |
| Step 1: 25K–30K two-teacher sub-panel distillation | `$20–$30` | ~4–6 h API | Clean 3-class consensus dataset |
| Step 2: `YOLO11m-v5` training + 968K scan | `$0` | ~12h + ~28h RTX 4090 | `v5_subpanel_boxes.jsonl` + CoMix `mAP` |
| Step 3: 200-book Gold Re-ID eval (exemplar grounding) | `$5–$10` | ~30 min API | Series-disjoint Gold Re-ID + Speaker eval |
| Step 4: Sequence-aware `Stage 5` Entity/Speaker model | `$0` | ~6–12h RTX 4090 | Character Re-ID + Speaker-Linking weights + V5 Search filters (*"find every panel with Rocket Raccoon"*) |
| **Total** | **`~$25–$45`** | Local RTX 4090 | Publishable V5 benchmark & character-indexed comic search |
