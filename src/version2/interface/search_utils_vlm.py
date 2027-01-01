"""Search utilities for the Stage 3 VLM web viewer."""

import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as T
import zarr
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


_TOKENIZER = None


def _get_tokenizer():
    global _TOKENIZER
    if _TOKENIZER is None:
        from transformers import AutoTokenizer
        _TOKENIZER = AutoTokenizer.from_pretrained(
            "sentence-transformers/all-MiniLM-L6-v2"
        )
    return _TOKENIZER


class EmbeddingGemma2QueryEncoder:
    """Unified V4 query encoder backed by google/embeddinggemma-2 (Vision+Text)."""

    def __init__(
        self,
        model_id: str = "google/embeddinggemma-2",
        device="cuda",
        soft_tokens: int = 140,
        truncate_dim: int | None = None,
        max_crop_side: int = 640,
        local_files_only: bool = True,
    ):
        from sentence_transformers import SentenceTransformer

        self.model_id = model_id
        self.device = str(device)
        self.soft_tokens = int(soft_tokens)
        self.truncate_dim = truncate_dim if (truncate_dim and truncate_dim < 768) else None
        self.max_crop_side = int(max_crop_side)

        dtype = torch.bfloat16 if ("cuda" in self.device and torch.cuda.is_available()) else torch.float32
        print(
            f"Loading {model_id} (Vision+Text, soft_tokens={self.soft_tokens}, dim={truncate_dim or 768}, dtype={dtype})...",
            flush=True,
        )
        self.model = SentenceTransformer(
            model_id,
            device=self.device,
            model_kwargs={"dtype": dtype},
            config_kwargs={"audio_config": None},
            local_files_only=local_files_only,
        )
        proc = self.model[0].processor
        proc.image_processor.max_soft_tokens = self.soft_tokens
        proc.image_processor.image_seq_length = self.soft_tokens
        if hasattr(proc, "image_seq_length"):
            proc.image_seq_length = self.soft_tokens
        print("EmbeddingGemma-2 V4 query encoder ready.", flush=True)

    def _prepare_image(self, image_path: str) -> Image.Image:
        im = Image.open(image_path).convert("RGB")
        if self.max_crop_side > 0 and max(im.size) > self.max_crop_side:
            im.thumbnail((self.max_crop_side, self.max_crop_side), Image.Resampling.LANCZOS)
        return im

    def _enc_kwargs(self, prompt_name: str | None = None) -> dict:
        kw = {
            "batch_size": 1,
            "normalize_embeddings": True,
            "show_progress_bar": False,
            "convert_to_numpy": True,
        }
        if self.truncate_dim is not None:
            kw["truncate_dim"] = self.truncate_dim
        if prompt_name:
            kw["prompt_name"] = prompt_name
        return kw

    def encode_text(self, text_query: str) -> np.ndarray:
        emb = self.model.encode([text_query], **self._enc_kwargs(prompt_name="SearchQuery"))
        return np.asarray(emb, dtype=np.float32).reshape(1, -1)

    def encode_image(self, image_path: str) -> np.ndarray:
        im = self._prepare_image(image_path)
        emb = self.model.encode([im], **self._enc_kwargs())
        return np.asarray(emb, dtype=np.float32).reshape(1, -1)

    def encode_multimodal(self, image_path: str, text_query: str) -> np.ndarray:
        im = self._prepare_image(image_path)
        inp = {"text": f"<|image|> {text_query}" if text_query else "<|image|>", "image": im}
        emb = self.model.encode([inp], **self._enc_kwargs())
        return np.asarray(emb, dtype=np.float32).reshape(1, -1)


def load_gemma2_model(
    model_id: str = "google/embeddinggemma-2",
    device="cuda",
    soft_tokens: int = 140,
    truncate_dim: int | None = None,
    local_files_only: bool = True,
) -> EmbeddingGemma2QueryEncoder:
    return EmbeddingGemma2QueryEncoder(
        model_id=model_id,
        device=device,
        soft_tokens=soft_tokens,
        truncate_dim=truncate_dim,
        local_files_only=local_files_only,
    )


def load_model(checkpoint_path: str, device):
    """Load the legacy Stage 3 VLM model from checkpoint."""
    from stage3_panel_features_framework import PanelFeatureExtractor

    print(f"Loading checkpoint: {checkpoint_path}", flush=True)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    print("Instantiating PanelFeatureExtractor...", flush=True)
    model = PanelFeatureExtractor(
        visual_backbone="both",
        visual_fusion="attention",
        feature_dim=512,
        freeze_backbones=True,
    ).to(device)
    print("Loading state dict...", flush=True)
    state_dict = (
        checkpoint.get("model_state_dict", checkpoint)
        if isinstance(checkpoint, dict)
        else checkpoint
    )
    model.load_state_dict(state_dict)
    model.eval()
    print("Stage 3 model ready.", flush=True)
    return model


def load_dataset(
    zarr_path: str,
    metadata_path: str,
    manifest_path: str | None = None,
    vlm_cache_dir: str = "E:/vlm_cache",
    chunk_pages: int = 4096,
) -> dict:
    """
    Load zarr + metadata (+ optional manifest) into RAM efficiently using
    chunked streaming into preallocated float16 arrays (~9 GB for 4.9M 768-d panels).
    """
    print(f"Loading metadata: {metadata_path}", flush=True)
    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    print(f"Loaded {len(metadata):,} metadata rows", flush=True)

    # Prefer image_path stored directly in V4 metadata; fall back to manifest CSV if needed
    image_map = {}
    for row in metadata:
        ip = row.get("image_path")
        if ip:
            image_map[row["canonical_id"]] = ip

    if len(image_map) < len(metadata) and manifest_path and Path(manifest_path).exists():
        print(f"Loading manifest fallback: {manifest_path}", flush=True)
        with open(manifest_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                image_map.setdefault(row["canonical_id"], row["absolute_image_path"])
        print(f"Image map populated: {len(image_map):,} rows", flush=True)
    else:
        print(f"Resolved {len(image_map):,} image paths directly from metadata.", flush=True)

    print(f"Opening zarr: {zarr_path}", flush=True)
    root = zarr.open(zarr_path, mode="r")

    panel_masks_ds = root["panel_masks"]
    n_zarr = panel_masks_ds.shape[0]
    if len(metadata) > n_zarr:
        print(f"⚠️ Truncating metadata from {len(metadata):,} to {n_zarr:,} to match Zarr shape.", flush=True)
        metadata = metadata[:n_zarr]
    n_pages = len(metadata)

    is_stage4 = "contextualized_panels" in root
    panel_ds = root["contextualized_panels"] if is_stage4 else root["panel_embeddings"]
    strip_ds = root["strip_embeddings"] if is_stage4 else None
    boxes_ds = root["panel_boxes"] if "panel_boxes" in root else None
    dim = int(panel_ds.shape[-1])
    print(
        f"Detected {'Stage 4' if is_stage4 else 'Stage 3'} zarr format "
        f"(pages={n_pages:,}, dim={dim}, streaming chunks of {chunk_pages:,})...",
        flush=True,
    )

    # Pass 1: Read compact boolean panel_masks to know exact flat panel count (~15 MB for 968K pages)
    panel_masks = np.asarray(panel_masks_ds[:n_pages], dtype=bool)
    total_panels = int(panel_masks.sum())
    print(f"Preallocating float16 matrices: pages=({n_pages:,}, {dim}), panels=({total_panels:,}, {dim})...", flush=True)

    page_embs = np.zeros((n_pages, dim), dtype=np.float16)
    panel_embs = np.empty((total_panels, dim), dtype=np.float16)
    panel_page_idx = np.empty((total_panels,), dtype=np.int32)
    panel_slot_idx = np.empty((total_panels,), dtype=np.int16)
    panel_boxes = np.empty((total_panels, 4), dtype=np.float32) if boxes_ds is not None else None

    cursor = 0
    for start in range(0, n_pages, chunk_pages):
        end = min(start + chunk_pages, n_pages)
        m_chunk = panel_masks[start:end]
        p_chunk = np.asarray(panel_ds[start:end], dtype=np.float16)
        b_chunk = np.asarray(boxes_ds[start:end], dtype=np.float32) if boxes_ds is not None else None
        s_chunk = np.asarray(strip_ds[start:end], dtype=np.float16) if strip_ds is not None else None

        # Page embeddings
        if s_chunk is not None:
            page_embs[start:end] = s_chunk
        else:
            counts = m_chunk.sum(axis=1, keepdims=True)
            valid_rows = counts.squeeze(-1) > 0
            if np.any(valid_rows):
                masked_sum = (p_chunk[valid_rows].astype(np.float32) * m_chunk[valid_rows][..., None]).sum(axis=1)
                mean_v = masked_sum / np.maximum(counts[valid_rows], 1)
                norms = np.linalg.norm(mean_v, axis=1, keepdims=True) + 1e-8
                page_embs[start:end][valid_rows] = (mean_v / norms).astype(np.float16)

        # Flat valid panel embeddings (vectorized boolean indexing)
        rel_pages, rel_slots = np.nonzero(m_chunk)
        n_valid = len(rel_pages)
        if n_valid > 0:
            panel_embs[cursor : cursor + n_valid] = p_chunk[rel_pages, rel_slots]
            panel_page_idx[cursor : cursor + n_valid] = rel_pages.astype(np.int32) + start
            panel_slot_idx[cursor : cursor + n_valid] = rel_slots.astype(np.int16)
            if panel_boxes is not None and b_chunk is not None:
                panel_boxes[cursor : cursor + n_valid] = b_chunk[rel_pages, rel_slots]
            cursor += n_valid

    canonical_to_idx = {meta["canonical_id"]: i for i, meta in enumerate(metadata)}
    # Fast page->panel offset map so we don't store a 5M-entry Python dict of tuples
    page_panel_offsets = np.zeros(n_pages + 1, dtype=np.int64)
    np.cumsum(panel_masks.sum(axis=1), out=page_panel_offsets[1:])

    ram_gb = (page_embs.nbytes + panel_embs.nbytes + panel_page_idx.nbytes + panel_slot_idx.nbytes) / (1024 ** 3)
    print(
        f"Dataset ready: {n_pages:,} pages, {total_panels:,} panels, dim={dim} ({ram_gb:.2f} GB RAM)",
        flush=True,
    )
    return {
        "metadata": metadata,
        "image_map": image_map,
        "page_embs": page_embs,
        "panel_embs": panel_embs,
        "panel_page_idx": panel_page_idx,
        "panel_slot_idx": panel_slot_idx,
        "panel_boxes": panel_boxes,
        "page_panel_offsets": page_panel_offsets,
        "canonical_to_idx": canonical_to_idx,
        "dim": dim,
        "zarr_attrs": dict(root.attrs),
        "vlm_cache_dir": Path(vlm_cache_dir),
    }


def _to_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return " ".join(str(x) for x in value if x)
    return str(value)


def _extract_page_number(canonical_id: str) -> str:
    page_name = canonical_id.split("/")[-1]
    matches = [
        r"page[_\- ]?(\d+)$",
        r"p(\d+)$",
        r"[_\- ](\d+)$",
    ]
    stem = Path(page_name).stem
    for pattern in matches:
        match = re.search(pattern, stem, flags=re.IGNORECASE)
        if match:
            return match.group(1).lstrip("0") or "0"
    return ""


def _display_parts(canonical_id: str) -> tuple:
    parts = canonical_id.split("/")
    page_name = parts[-1] if parts else canonical_id
    comic_name = parts[-2] if len(parts) > 1 else canonical_id
    return comic_name, page_name, _extract_page_number(canonical_id)


def _load_vlm_json(dataset: dict, canonical_id: str) -> dict:
    path = dataset["vlm_cache_dir"] / f"{canonical_id}.json"
    if not path.exists():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _get_panels(vlm_data: dict) -> list:
    panels = vlm_data.get("panels") or []
    if isinstance(panels, dict):
        panels = list(panels.values())
    if not isinstance(panels, list):
        return []
    # Match precompute_stage3_gemma2_v4.py ordering (sorted by panel_number)
    if panels and isinstance(panels[0], dict) and "panel_number" in panels[0]:
        try:
            panels = sorted(panels, key=lambda p: int(p.get("panel_number", 0)))
        except Exception:
            pass
    return panels


def _panel_text(panel: dict) -> str:
    parts = []
    cap = _to_text(panel.get("caption")).strip()
    desc = _to_text(panel.get("description")).strip()
    if cap and cap.lower() != desc.lower():
        parts.append(cap)
    if desc:
        parts.append(desc)
    # V4 schema: speakers[{character, dialogue}]
    for sp in (panel.get("speakers") or []):
        if isinstance(sp, dict):
            txt = _to_text(sp.get("dialogue")).strip()
            if txt:
                parts.append(txt)
    # Legacy V2 schema: text_content[{speaker, text}]
    for tc in (panel.get("text_content") or []):
        if not isinstance(tc, dict):
            continue
        txt = _to_text(tc.get("text")).strip()
        if txt:
            parts.append(txt)
    return " ".join(parts).strip()


def _panel_dialogue_lines(panel: dict) -> list:
    lines = []
    # V4 schema: speakers[{character, dialogue, speech_type}]
    for sp in (panel.get("speakers") or []):
        if not isinstance(sp, dict):
            continue
        txt = _to_text(sp.get("dialogue")).strip()
        if not txt:
            continue
        who = _to_text(sp.get("character")).strip()
        if who and who.lower() != "unknown":
            lines.append(f"{who}: {txt}")
        else:
            lines.append(txt)
    # Legacy V2 schema fallback
    if not lines:
        for tc in (panel.get("text_content") or []):
            if not isinstance(tc, dict):
                continue
            txt = _to_text(tc.get("text")).strip()
            if not txt:
                continue
            speaker = _to_text(tc.get("speaker")).strip()
            if speaker:
                lines.append(f"{speaker}: {txt}")
            else:
                lines.append(txt)
    return lines


def _page_text_preview(vlm_data: dict, max_panels: int = 4, max_chars: int = 500) -> str:
    texts = []
    for panel in _get_panels(vlm_data)[:max_panels]:
        if not isinstance(panel, dict):
            continue
        panel_text = _panel_text(panel)
        if panel_text:
            texts.append(panel_text)
    preview = " | ".join(texts)
    if len(preview) > max_chars:
        preview = preview[: max_chars - 3].rstrip() + "..."
    return preview


def _enrich_result(dataset: dict, result: dict) -> dict:
    canonical_id = result["canonical_id"]
    comic_name, page_name, page_number = _display_parts(canonical_id)
    enriched = dict(result)
    enriched["comic_name"] = comic_name
    enriched["page_name"] = page_name
    enriched["page_number"] = page_number

    vlm_data = _load_vlm_json(dataset, canonical_id)
    if "overall_summary" not in enriched or not enriched.get("overall_summary"):
        enriched["overall_summary"] = _to_text(vlm_data.get("overall_summary")).strip()

    if "panel_idx" in enriched:
        panels = _get_panels(vlm_data)
        idx = enriched["panel_idx"]
        if 0 <= idx < len(panels) and isinstance(panels[idx], dict):
            enriched["panel_caption"] = _to_text(panels[idx].get("caption")).strip()
            enriched["panel_text"] = _panel_text(panels[idx])
            enriched["panel_description"] = _to_text(panels[idx].get("description")).strip()
            enriched["panel_dialogue"] = _panel_dialogue_lines(panels[idx])
            enriched["panel_box"] = panels[idx].get("box_2d")
        else:
            enriched["panel_caption"] = ""
            enriched["panel_text"] = ""
            enriched["panel_description"] = ""
            enriched["panel_dialogue"] = []
            enriched["panel_box"] = None
    else:
        enriched["page_text_preview"] = _page_text_preview(vlm_data)

    return enriched


def get_panel_flat_index(dataset: dict, canonical_id: str, panel_idx: int) -> int | None:
    """Resolve (canonical_id, panel_idx) -> flat index in dataset['panel_embs'] in O(1)."""
    page_idx = dataset["canonical_to_idx"].get(canonical_id)
    if page_idx is None:
        return None
    offsets = dataset["page_panel_offsets"]
    start = int(offsets[page_idx])
    end = int(offsets[page_idx + 1])
    for flat_idx in range(start, end):
        if int(dataset["panel_slot_idx"][flat_idx]) == panel_idx:
            return flat_idx
    if 0 <= panel_idx < (end - start):
        return start + panel_idx
    return None


def get_panel_crop(dataset: dict, canonical_id: str, panel_idx: int):
    """Return a PIL crop for a panel result, or None if unavailable."""
    image_path = dataset["image_map"].get(canonical_id)
    if not image_path or not Path(image_path).exists():
        return None

    box_norm_01 = None
    # Fast path: use precomputed panel_boxes from V4 Zarr if available
    if dataset.get("panel_boxes") is not None:
        flat_idx = get_panel_flat_index(dataset, canonical_id, panel_idx)
        if flat_idx is not None:
            b = dataset["panel_boxes"][flat_idx]
            if b[2] > b[0] and b[3] > b[1]:
                box_norm_01 = [float(b[0]), float(b[1]), float(b[2]), float(b[3])]

    if box_norm_01 is None:
        vlm_data = _load_vlm_json(dataset, canonical_id)
        panels = _get_panels(vlm_data)
        if panel_idx < 0 or panel_idx >= len(panels):
            return None
        panel = panels[panel_idx]
        if not isinstance(panel, dict):
            return None
        box_2d = panel.get("box_2d")
        if not isinstance(box_2d, (list, tuple)) or len(box_2d) != 4:
            return None
        try:
            y1, x1, y2, x2 = [float(v) if v is not None else 0.0 for v in box_2d]
            box_norm_01 = [y1 / 1000.0, x1 / 1000.0, y2 / 1000.0, x2 / 1000.0]
        except (TypeError, ValueError):
            return None

    image = Image.open(image_path).convert("RGB")
    page_w, page_h = image.size
    y1, x1, y2, x2 = box_norm_01
    px1 = max(0, int(x1 * page_w))
    py1 = max(0, int(y1 * page_h))
    px2 = min(page_w, int(x2 * page_w))
    py2 = min(page_h, int(y2 * page_h))

    if px2 <= px1 or py2 <= py1:
        return None

    return image.crop((px1, py1, px2, py2))


def get_embedding_for_text(model, text_query: str, device) -> np.ndarray:
    """
    Encode text query using EmbeddingGemma-2 or legacy PanelFeatureExtractor.

    Returns:
        (1, D) numpy array
    """
    if isinstance(model, EmbeddingGemma2QueryEncoder):
        return model.encode_text(text_query)

    tokenizer = _get_tokenizer()
    enc = tokenizer(
        [text_query],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=128,
    )
    with torch.no_grad():
        emb = model.encode_text_only(
            enc["input_ids"].to(device),
            enc["attention_mask"].to(device),
        )
    return emb.cpu().numpy()


def get_embedding_for_image(model, image_path: str, device) -> tuple:
    """
    Encode image query using EmbeddingGemma-2 or legacy Stage 3 model.

    Returns:
        (panel_emb, page_emb), both (1, D)
    """
    if isinstance(model, EmbeddingGemma2QueryEncoder):
        emb_np = model.encode_image(image_path)
        return emb_np, emb_np

    transform = T.Compose(
        [
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )

    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image).unsqueeze(0).to(device)

    tokenizer = _get_tokenizer()
    enc = tokenizer(
        [""],
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=128,
    )

    batch = {
        "images": image_tensor,
        "input_ids": enc["input_ids"].to(device),
        "attention_mask": enc["attention_mask"].to(device),
        "comp_feats": torch.zeros(1, 7, device=device),
        "modality_mask": torch.tensor([[1.0, 0.0, 1.0]], device=device),
    }

    with torch.no_grad():
        emb = model(batch)

    emb_np = emb.cpu().numpy()
    return emb_np, emb_np


def get_embedding_for_multimodal(model, image_path: str, text_query: str, device) -> tuple:
    """
    Encode a combined image+text query using EmbeddingGemma-2 or legacy Stage 3 model.

    Returns:
        (panel_emb, page_emb), both (1, D)
    """
    if isinstance(model, EmbeddingGemma2QueryEncoder):
        emb_np = model.encode_multimodal(image_path, text_query)
        return emb_np, emb_np

    transform = T.Compose(
        [
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )

    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image).unsqueeze(0).to(device)

    tokenizer = _get_tokenizer()
    enc = tokenizer(
        [text_query],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=128,
    )

    batch = {
        "images": image_tensor,
        "input_ids": enc["input_ids"].to(device),
        "attention_mask": enc["attention_mask"].to(device),
        "comp_feats": torch.zeros(1, 7, device=device),
        "modality_mask": torch.tensor([[1.0, 1.0, 0.0]], device=device),
    }

    with torch.no_grad():
        emb = model(batch)

    emb_np = emb.cpu().numpy()
    return emb_np, emb_np


def cosine_search(query_emb: np.ndarray, database_embs: np.ndarray, top_k: int = 12) -> tuple:
    """
    Memory-efficient batched cosine similarity search (supports float16 DB matrices).

    Returns:
        (top_indices, top_similarities)
    """
    q = query_emb.reshape(1, -1).astype(np.float32)
    q = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-8)

    chunk_size = 65536
    n_rows = database_embs.shape[0]
    all_scores = np.empty(n_rows, dtype=np.float32)

    for start in range(0, n_rows, chunk_size):
        end = min(start + chunk_size, n_rows)
        batch = database_embs[start:end].astype(np.float32, copy=False)
        norms = np.linalg.norm(batch, axis=1, keepdims=True) + 1e-8
        all_scores[start:end] = (batch @ q.T).squeeze(-1) / norms.squeeze(-1)

    top_k = min(top_k, n_rows)
    top_idx = np.argpartition(all_scores, -top_k)[-top_k:]
    top_idx = top_idx[np.argsort(all_scores[top_idx])[::-1]]
    return top_idx, all_scores[top_idx]


def find_similar_pages(dataset: dict, query_emb: np.ndarray, top_k: int = 12) -> list:
    """Search page embeddings."""
    top_idx, top_scores = cosine_search(query_emb, dataset["page_embs"], top_k)
    results = []
    for rank, (idx, sim) in enumerate(zip(top_idx, top_scores), 1):
        meta = dataset["metadata"][int(idx)]
        results.append(
            {
                "rank": rank,
                "canonical_id": meta["canonical_id"],
                "similarity": float(sim),
                "num_panels": meta.get("num_panels", 0),
                "overall_summary": meta.get("overall_summary", ""),
            }
        )
    return [_enrich_result(dataset, r) for r in results]


def find_similar_panels(dataset: dict, query_emb: np.ndarray, top_k: int = 12) -> list:
    """Search panel embeddings."""
    top_idx, top_scores = cosine_search(query_emb, dataset["panel_embs"], top_k)
    metadata = dataset["metadata"]
    page_idxs = dataset["panel_page_idx"]
    slot_idxs = dataset["panel_slot_idx"]
    results = []
    for rank, (idx, sim) in enumerate(zip(top_idx, top_scores), 1):
        flat_i = int(idx)
        page_i = int(page_idxs[flat_i])
        panel_i = int(slot_idxs[flat_i])
        canonical_id = metadata[page_i]["canonical_id"]
        results.append(
            {
                "rank": rank,
                "canonical_id": canonical_id,
                "panel_idx": panel_i,
                "similarity": float(sim),
            }
        )
    return [_enrich_result(dataset, r) for r in results]


def make_json_serializable(obj):
    """Recursively convert numpy types to Python natives."""
    if isinstance(obj, (np.ndarray, np.generic)):
        return obj.tolist()
    if isinstance(obj, dict):
        return {str(k): make_json_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [make_json_serializable(v) for v in obj]
    if hasattr(obj, "item"):
        return obj.item()
    return obj
