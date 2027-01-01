#!/usr/bin/env python3
"""
Clean V4 Stage 3 Multimodal Panel Embedding Precomputer (EmbeddingGemma-2).

Replaces legacy SigLIP + ResNet50 + MiniLM/Qwen with a single unified
`google/embeddinggemma-2` (439M Vision+Text, audio_config=None) backbone.

Writes Zarr v2 (`panel_embeddings`, `panel_masks`, `panel_boxes`, `done_mask`)
and `metadata.json` directly compatible with:
  - `src/version2/train_stage4.py` / `stage4_dataset.py`
  - `src/version2/interface/search_server_stage4.py`

Run in the `st-gemma2` conda environment (`sentence-transformers>=6.1.0`, `zarr<3`):
  python src/version2/precompute_stage3_gemma2_v4.py ^
    --boxes_jsonl data/validated_panel_dataset_v1/v4_yolo11m_boxes.jsonl ^
    --vlm_cache_dir E:/vlm_cache_v4 ^
    --output_zarr E:/v4_stage3_embeddings.zarr ^
    --output_metadata E:/v4_stage3_metadata.json ^
    --soft_tokens 140 --batch_size 64 --io_workers 4 --resume
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageFile
import torch
from tqdm import tqdm
import zarr
from sentence_transformers import SentenceTransformer

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None


def norm_cid(cid: str) -> str:
    s = str(cid).strip().replace("\\", "/")
    for ext in (".jpg", ".jpeg", ".png", ".webp"):
        if s.lower().endswith(ext):
            s = s[: -len(ext)]
    return s.lower()


def alt_cid(cid: str) -> str:
    return norm_cid(cid).replace("/", "_")


def format_panel_text(panel: Dict) -> str:
    """Build clean schema-agnostic panel text from V4 (or V2/V3) VLM JSON."""
    parts: List[str] = []
    cap = str(panel.get("caption") or "").strip()
    desc = str(panel.get("description") or "").strip()
    if cap and cap.lower() != desc.lower():
        parts.append(cap)
    if desc:
        parts.append(desc)

    spks = panel.get("speakers") or []
    if isinstance(spks, list):
        for s in spks:
            if isinstance(s, dict):
                who = str(s.get("character") or "").strip()
                txt = str(s.get("dialogue") or "").strip()
                if txt:
                    parts.append(f"{who}: {txt}" if who and who.lower() != "unknown" else txt)
            elif isinstance(s, str) and s.strip():
                parts.append(s.strip())

    # Fallback for legacy V2 `text` / `dialogue` lists if ever present
    if not spks:
        for field in ("dialogue", "text", "text_content"):
            val = panel.get(field)
            if isinstance(val, list):
                for item in val:
                    if isinstance(item, str) and item.strip():
                        parts.append(item.strip())
                    elif isinstance(item, dict):
                        t = str(item.get("text") or item.get("dialogue") or "").strip()
                        if t:
                            parts.append(t)
            elif isinstance(val, str) and val.strip():
                parts.append(val.strip())

    return " | ".join(parts)


def build_image_lookup(boxes_jsonl: Path, needed_keys: Optional[set] = None) -> Dict[str, str]:
    """Stream v4_yolo11m_boxes.jsonl to map normalized canonical_id -> local image_path."""
    t0 = time.time()
    lookup: Dict[str, str] = {}
    n_lines = 0
    with open(boxes_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            n_lines += 1
            d = json.loads(line)
            cid = str(d.get("canonical_id") or "")
            ip = d.get("image_path")
            if not cid or not ip:
                continue
            k1 = norm_cid(cid)
            k2 = alt_cid(cid)
            k3 = k1.split("/")[-1]
            if needed_keys is not None:
                if k1 not in needed_keys and k2 not in needed_keys and k3 not in needed_keys:
                    continue
            lookup[k1] = ip
            lookup[k2] = ip
            lookup.setdefault(k3, ip)
    print(f"Indexed {len(lookup):,} path keys from {n_lines:,} box rows in {time.time() - t0:.1f}s", flush=True)
    return lookup


def resolve_image_path(cid: str, lookup: Dict[str, str]) -> Optional[str]:
    k1 = norm_cid(cid)
    return lookup.get(k1) or lookup.get(alt_cid(cid)) or lookup.get(k1.split("/")[-1])


def discover_pages(
    vlm_cache_dir: Optional[Path],
    sample_jsonl: Optional[Path],
    boxes_jsonl: Path,
    limit: Optional[int] = None,
) -> Tuple[List[Dict], Dict[str, str]]:
    """
    Build deterministic page list.
    Each item has: {'canonical_id', 'source_type': 'jsonl'|'file', 'data'|'json_path', 'image_path'}.
    """
    raw_entries: List[Dict] = []
    needed_keys: Optional[set] = None

    if sample_jsonl is not None:
        needed_keys = set()
        with open(sample_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                d = json.loads(line)
                cid = str(d.get("canonical_id") or "")
                if not cid:
                    continue
                raw_entries.append({"canonical_id": cid, "source_type": "jsonl", "data": d})
                needed_keys.add(norm_cid(cid))
                needed_keys.add(alt_cid(cid))
                needed_keys.add(norm_cid(cid).split("/")[-1])
                if limit and len(raw_entries) >= limit:
                    break
        print(f"Loaded {len(raw_entries):,} sample pages from {sample_jsonl}", flush=True)
    elif vlm_cache_dir is not None:
        # Fast O(N) single pass over boxes_jsonl: avoids a 15-30 min rglob over 968K HDD files
        # and guarantees 100% deterministic Zarr row indexing across --resume runs.
        t0 = time.time()
        pages: List[Dict] = []
        seen_cids = set()
        dupes = 0
        with open(boxes_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                d = json.loads(line)
                cid = str(d.get("canonical_id") or "")
                ip = d.get("image_path")
                if not cid or not ip:
                    continue
                if cid in seen_cids:
                    dupes += 1
                    continue
                seen_cids.add(cid)
                jp = vlm_cache_dir / f"{cid}.json"
                pages.append({
                    "canonical_id": cid,
                    "source_type": "file",
                    "json_path": str(jp),
                    "image_path": ip,
                })
                if limit and len(pages) >= limit:
                    break
        print(
            f"Indexed {len(pages):,} unique V4 pages from {boxes_jsonl.name} "
            f"(skipped {dupes:,} duplicate canonical_ids) in {time.time() - t0:.1f}s",
            flush=True,
        )
        return pages, {}
    else:
        raise ValueError("Must specify either --vlm_cache_dir or --sample_jsonl")

    lookup = build_image_lookup(boxes_jsonl, needed_keys=needed_keys)

    # Filter to pages whose image_path resolves cleanly
    pages: List[Dict] = []
    unresolved = 0
    for e in raw_entries:
        ip = resolve_image_path(e["canonical_id"], lookup)
        if not ip:
            unresolved += 1
            continue
        e["image_path"] = ip
        pages.append(e)

    print(
        f"Resolved pages: {len(pages):,} ready | {unresolved:,} unresolved against {boxes_jsonl.name}",
        flush=True,
    )
    return pages, lookup


def load_and_crop_page(
    page_idx: int,
    entry: Dict,
    max_panels: int,
    max_crop_side: int,
    mode: str,
    max_text_chars: int = 1000,
) -> Dict:
    """Worker function: load VLM JSON (if file) + open page image + crop valid panels."""
    try:
        if entry["source_type"] == "jsonl":
            d = entry["data"]
        else:
            with open(entry["json_path"], "r", encoding="utf-8") as f:
                d = json.load(f)
    except Exception:
        return {"page_idx": page_idx, "ok": False, "panels": [], "width": 0, "height": 0}

    cid = str(d.get("canonical_id") or entry["canonical_id"])
    raw_panels = d.get("panels") or []
    if not raw_panels:
        return {"page_idx": page_idx, "ok": True, "cid": cid, "panels": [], "width": 0, "height": 0}

    # Sort panels by panel_number to guarantee clean reading order
    try:
        raw_panels = sorted(raw_panels, key=lambda p: int(p.get("panel_number", 0)))
    except Exception:
        pass
    raw_panels = raw_panels[:max_panels]

    im = None
    W, H = int(d.get("image_width") or 0), int(d.get("image_height") or 0)
    if mode in ("joint", "image"):
        ip = entry["image_path"]
        if not os.path.exists(ip):
            return {"page_idx": page_idx, "ok": False, "cid": cid, "panels": [], "width": W, "height": H}
        try:
            im = Image.open(ip).convert("RGB")
            W, H = im.size
        except Exception:
            return {"page_idx": page_idx, "ok": False, "cid": cid, "panels": [], "width": W, "height": H}
        if W < 32 or H < 32:
            return {"page_idx": page_idx, "ok": False, "cid": cid, "panels": [], "width": W, "height": H}

    cropped_panels: List[Dict] = []
    for p in raw_panels:
        box = p.get("box_2d")
        if not box or len(box) != 4:
            continue
        ymin, xmin, ymax, xmax = [float(v) for v in box]
        norm_box = [
            max(0.0, min(1.0, ymin / 1000.0)),
            max(0.0, min(1.0, xmin / 1000.0)),
            max(0.0, min(1.0, ymax / 1000.0)),
            max(0.0, min(1.0, xmax / 1000.0)),
        ]
        crop = None
        if im is not None:
            x1 = max(0, min(W - 1, int(round(norm_box[1] * W))))
            y1 = max(0, min(H - 1, int(round(norm_box[0] * H))))
            x2 = max(x1 + 8, min(W, int(round(norm_box[3] * W))))
            y2 = max(y1 + 8, min(H, int(round(norm_box[2] * H))))
            if (x2 - x1) < 16 or (y2 - y1) < 16:
                continue
            crop = im.crop((x1, y1, x2, y2))
            if max_crop_side > 0 and max(crop.size) > max_crop_side:
                crop.thumbnail((max_crop_side, max_crop_side), Image.Resampling.LANCZOS)

        txt = format_panel_text(p)
        if max_text_chars > 0 and len(txt) > max_text_chars:
            txt = txt[:max_text_chars]
        cropped_panels.append({
            "image": crop,
            "text": txt,
            "box": norm_box,
        })

    return {
        "page_idx": page_idx,
        "ok": True,
        "cid": cid,
        "panels": cropped_panels,
        "width": W,
        "height": H,
    }


def open_or_create_zarr(
    zarr_path: Path,
    n_pages: int,
    max_panels: int,
    dim: int,
    resume: bool,
    attrs_meta: Dict,
) -> zarr.Group:
    if resume and zarr_path.exists():
        root = zarr.open_group(str(zarr_path), mode="r+")
        pe = root["panel_embeddings"]
        if pe.shape != (n_pages, max_panels, dim):
            raise ValueError(
                f"Existing Zarr shape {pe.shape} != requested {(n_pages, max_panels, dim)}. "
                f"Delete {zarr_path} or omit --resume."
            )
        done_count = int(np.sum(root["done_mask"][:]))
        print(f"Resuming Zarr {zarr_path}: {done_count:,}/{n_pages:,} pages already done.", flush=True)
        return root

    zarr_path.parent.mkdir(parents=True, exist_ok=True)
    root = zarr.open_group(str(zarr_path), mode="w")
    chunk_rows = min(256, max(1, n_pages))
    root.create_dataset(
        "panel_embeddings",
        shape=(n_pages, max_panels, dim),
        chunks=(chunk_rows, max_panels, dim),
        dtype=np.float16,
        fill_value=0.0,
    )
    root.create_dataset(
        "panel_masks",
        shape=(n_pages, max_panels),
        chunks=(chunk_rows, max_panels),
        dtype=bool,
        fill_value=False,
    )
    root.create_dataset(
        "panel_boxes",
        shape=(n_pages, max_panels, 4),
        chunks=(chunk_rows, max_panels, 4),
        dtype=np.float32,
        fill_value=0.0,
    )
    root.create_dataset(
        "done_mask",
        shape=(n_pages,),
        chunks=(min(4096, max(1, n_pages)),),
        dtype=bool,
        fill_value=False,
    )
    for k, v in attrs_meta.items():
        root.attrs[k] = v
    return root


def encode_chunk_length_sorted(
    model: SentenceTransformer,
    items: List[Dict],
    mode: str,
    batch_size: int,
    truncate_dim: Optional[int],
) -> np.ndarray:
    """Sort panels by text length before batching to minimize padding bloat."""
    if not items:
        return np.zeros((0, truncate_dim or 768), dtype=np.float32)

    if mode == "joint":
        inputs = [{"text": f"<|image|> {it['text']}" if it["text"] else "<|image|>", "image": it["image"]} for it in items]
        lengths = [len(it["text"]) for it in items]
    elif mode == "image":
        inputs = [it["image"] for it in items]
        lengths = [it["image"].size[0] * it["image"].size[1] for it in items]
    else:  # text
        inputs = [it["text"] or " " for it in items]
        lengths = [len(it["text"]) for it in items]

    order = np.argsort(lengths)
    sorted_inputs = [inputs[i] for i in order]

    enc_kwargs = {
        "batch_size": batch_size,
        "normalize_embeddings": True,
        "show_progress_bar": False,
        "convert_to_numpy": True,
    }
    if truncate_dim is not None and truncate_dim < 768:
        enc_kwargs["truncate_dim"] = truncate_dim
    if mode == "text":
        enc_kwargs["prompt_name"] = "Document"

    sorted_emb = model.encode(sorted_inputs, **enc_kwargs).astype(np.float32)

    # Restore original order
    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(len(order))
    return sorted_emb[inv_order]


def write_metadata(metadata_path: Path, pages: List[Dict], panel_masks_arr: np.ndarray, dims_wh: List[Tuple[int, int]]):
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    meta = []
    for i, e in enumerate(pages):
        n_valid = int(np.sum(panel_masks_arr[i]))
        w, h = dims_wh[i]
        meta.append({
            "canonical_id": e["canonical_id"],
            "sequence_index": i,
            "num_panels": n_valid,
            "image_path": e["image_path"],
            "width": w,
            "height": h,
        })
    tmp = metadata_path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(meta, f)
    tmp.replace(metadata_path)


def main():
    parser = argparse.ArgumentParser(description="Precompute Clean V4 Stage 3 Embeddings via EmbeddingGemma-2")
    parser.add_argument("--boxes_jsonl", type=str, required=True, help="Path to v4_yolo11m_boxes.jsonl")
    parser.add_argument("--vlm_cache_dir", type=str, default=None, help="Directory of V4 VLM JSON files (e.g. E:/vlm_cache_v4)")
    parser.add_argument("--sample_jsonl", type=str, default=None, help="Optional JSONL of V4 pages for dry runs")
    parser.add_argument("--output_zarr", type=str, required=True, help="Output Zarr v2 path (e.g. E:/v4_stage3_embeddings.zarr)")
    parser.add_argument("--output_metadata", type=str, required=True, help="Output metadata.json path")
    parser.add_argument("--model_id", type=str, default="google/embeddinggemma-2")
    parser.add_argument("--mode", type=str, default="joint", choices=["joint", "image", "text"])
    parser.add_argument("--soft_tokens", type=int, default=140, choices=[70, 140, 280, 560, 1120])
    parser.add_argument("--truncate_dim", type=int, default=768, choices=[128, 256, 512, 768])
    parser.add_argument("--max_panels", type=int, default=16)
    parser.add_argument("--max_crop_side", type=int, default=640)
    parser.add_argument("--max_text_chars", type=int, default=1000, help="Cap outlier panel text to prevent batch padding spikes")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--chunk_pages", type=int, default=128, help="Pages per I/O+GPU chunk")
    parser.add_argument("--io_workers", type=int, default=4, help="ThreadPool workers prefetching crops from disk")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on number of pages")
    parser.add_argument("--resume", action="store_true", help="Resume from existing Zarr done_mask")
    parser.add_argument("--local_files_only", action="store_true", help="Force offline HF cache load")
    args = parser.parse_args()

    t_start = time.time()
    pages, _ = discover_pages(
        vlm_cache_dir=Path(args.vlm_cache_dir) if args.vlm_cache_dir else None,
        sample_jsonl=Path(args.sample_jsonl) if args.sample_jsonl else None,
        boxes_jsonl=Path(args.boxes_jsonl),
        limit=args.limit,
    )
    if not pages:
        raise RuntimeError("No resolvable pages found.")

    n_pages = len(pages)
    dim = args.truncate_dim
    zarr_path = Path(args.output_zarr)
    metadata_path = Path(args.output_metadata)

    root = open_or_create_zarr(
        zarr_path=zarr_path,
        n_pages=n_pages,
        max_panels=args.max_panels,
        dim=dim,
        resume=args.resume,
        attrs_meta={
            "model_id": args.model_id,
            "mode": args.mode,
            "soft_tokens": args.soft_tokens,
            "dim": dim,
            "max_panels": args.max_panels,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        },
    )

    done_mask = root["done_mask"][:]
    pending_indices = [i for i in range(n_pages) if not done_mask[i]]
    print(f"Pending pages to encode: {len(pending_indices):,} / {n_pages:,}", flush=True)

    dims_wh: List[Tuple[int, int]] = [(0, 0)] * n_pages
    if pending_indices:
        # Load EmbeddingGemma-2 with only the modalities we need
        config_kwargs = {"audio_config": None}
        if args.mode == "text":
            config_kwargs["vision_config"] = None

        print(
            f"Loading {args.model_id} (mode={args.mode}, soft_tokens={args.soft_tokens}, dim={dim}, bf16)...",
            flush=True,
        )
        t_load = time.time()
        model = SentenceTransformer(
            args.model_id,
            device="cuda" if torch.cuda.is_available() else "cpu",
            model_kwargs={"dtype": torch.bfloat16 if torch.cuda.is_available() else torch.float32},
            config_kwargs=config_kwargs,
            local_files_only=args.local_files_only,
        )
        if args.mode in ("joint", "image"):
            proc = model[0].processor
            proc.image_processor.max_soft_tokens = args.soft_tokens
            proc.image_processor.image_seq_length = args.soft_tokens
            if hasattr(proc, "image_seq_length"):
                proc.image_seq_length = args.soft_tokens
        print(f"Model loaded in {time.time() - t_load:.1f}s on {model.device}", flush=True)

        # Split pending indices into chunks and pipeline disk prefetch with GPU encoding
        chunks = [
            pending_indices[s : s + args.chunk_pages]
            for s in range(0, len(pending_indices), args.chunk_pages)
        ]

        total_panels_encoded = 0
        total_pages_ok = 0
        total_pages_err = 0
        t_enc_start = time.time()

        def prefetch_chunk(idx_chunk: List[int]) -> List[Dict]:
            with ThreadPoolExecutor(max_workers=args.io_workers) as ex:
                futs = [
                    ex.submit(
                        load_and_crop_page,
                        pi,
                        pages[pi],
                        args.max_panels,
                        args.max_crop_side,
                        args.mode,
                        args.max_text_chars,
                    )
                    for pi in idx_chunk
                ]
                return [f.result() for f in futs]

        # Double-buffer: prefetch next chunk on background thread while GPU encodes current chunk
        pbar = tqdm(total=len(pending_indices), desc=f"Gemma2-{args.mode}-{args.soft_tokens}t", unit="page")
        with ThreadPoolExecutor(max_workers=1) as prefetcher:
            next_future = prefetcher.submit(prefetch_chunk, chunks[0])

            for ci, idx_chunk in enumerate(chunks):
                loaded_pages = next_future.result()
                if ci + 1 < len(chunks):
                    next_future = prefetcher.submit(prefetch_chunk, chunks[ci + 1])

                # Flatten all valid panels in this chunk
                flat_items: List[Dict] = []
                panel_owner: List[Tuple[int, int]] = []  # (page_idx, slot_idx)

                for lp in loaded_pages:
                    pi = lp["page_idx"]
                    dims_wh[pi] = (lp["width"], lp["height"])
                    if not lp["ok"]:
                        total_pages_err += 1
                        continue
                    total_pages_ok += 1
                    for slot, pan in enumerate(lp["panels"][: args.max_panels]):
                        flat_items.append(pan)
                        panel_owner.append((pi, slot))

                # Encode all panels in this chunk (length-sorted!)
                if flat_items:
                    embs = encode_chunk_length_sorted(
                        model=model,
                        items=flat_items,
                        mode=args.mode,
                        batch_size=args.batch_size,
                        truncate_dim=dim,
                    )
                    total_panels_encoded += len(flat_items)
                else:
                    embs = np.zeros((0, dim), dtype=np.float32)

                # Scatter into contiguous block buffers and write cleanly to Zarr
                # Note: idx_chunk is sorted, but may be sparse on resume; group by page
                page_emb_buf: Dict[int, np.ndarray] = {}
                page_mask_buf: Dict[int, np.ndarray] = {}
                page_box_buf: Dict[int, np.ndarray] = {}
                for pi in idx_chunk:
                    page_emb_buf[pi] = np.zeros((args.max_panels, dim), dtype=np.float16)
                    page_mask_buf[pi] = np.zeros((args.max_panels,), dtype=bool)
                    page_box_buf[pi] = np.zeros((args.max_panels, 4), dtype=np.float32)

                for k, (pi, slot) in enumerate(panel_owner):
                    page_emb_buf[pi][slot] = embs[k].astype(np.float16)
                    page_mask_buf[pi][slot] = True
                    page_box_buf[pi][slot] = flat_items[k]["box"]

                # Contiguous slice write when indices are contiguous (normal case = 10x faster Zarr IO)
                if idx_chunk[-1] - idx_chunk[0] + 1 == len(idx_chunk):
                    s0, s1 = idx_chunk[0], idx_chunk[-1] + 1
                    root["panel_embeddings"][s0:s1] = np.stack([page_emb_buf[i] for i in idx_chunk], axis=0)
                    root["panel_masks"][s0:s1] = np.stack([page_mask_buf[i] for i in idx_chunk], axis=0)
                    root["panel_boxes"][s0:s1] = np.stack([page_box_buf[i] for i in idx_chunk], axis=0)
                    root["done_mask"][s0:s1] = True
                else:
                    for pi in idx_chunk:
                        root["panel_embeddings"][pi] = page_emb_buf[pi]
                        root["panel_masks"][pi] = page_mask_buf[pi]
                        root["panel_boxes"][pi] = page_box_buf[pi]
                        root["done_mask"][pi] = True

                elapsed = max(time.time() - t_enc_start, 1e-6)
                pps = total_panels_encoded / elapsed
                pbar.update(len(idx_chunk))
                pbar.set_postfix(panels=total_panels_encoded, pps=f"{pps:.1f}", err=total_pages_err)

                # Free PIL crops aggressively
                del flat_items, loaded_pages, embs

        pbar.close()
        dt_enc = max(time.time() - t_enc_start, 1e-6)
        pps_final = total_panels_encoded / dt_enc
        print(
            f"\nEncoded {total_panels_encoded:,} panels across {total_pages_ok:,} pages "
            f"({total_pages_err:,} I/O errs) in {dt_enc:.1f}s -> {pps_final:.1f} panels/sec "
            f"(proj 5.8M: {(5_800_000 / max(pps_final, 1e-3)) / 3600.0:.1f}h)",
            flush=True,
        )

    # Write Stage 4 + Search UI metadata JSON
    all_masks = root["panel_masks"][:]
    write_metadata(metadata_path, pages, all_masks, dims_wh)
    valid_pages = int(np.sum(np.any(all_masks, axis=1)))
    valid_panels = int(np.sum(all_masks))
    print(
        f"Saved Zarr -> {zarr_path} ({valid_pages:,} non-empty pages, {valid_panels:,} valid panels)\n"
        f"Saved Metadata -> {metadata_path}\n"
        f"Total wall time: {time.time() - t_start:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
