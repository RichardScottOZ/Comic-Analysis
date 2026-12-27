"""
Stage 3 Dataset Loader — VLM-Backed (Manifest-Driven)

Replaces stage3_dataset.py for Stage 3 training using the VLM analysis output
from batch_vlm_analysis_lithops_v2.py (stored locally via sync_vlm_cache.py).

Key differences from Stage3PanelDataset:
- Reads VLM JSONs (description + dialogue) instead of old OCR panel JSONs
- Converts Gemini box_2d [y1,x1,y2,x2] 0-1000 coordinates to pixel crops
- Panel text is description + all dialogue/caption text_content entries
- overall_summary included in metadata for future page-level use
- Direct canonical_id lookup with normalized fallback (no suffix map needed)

Output tensor shapes are identical to Stage3PanelDataset so train_stage3.py
and generate_stage3_embeddings.py need only import swaps.
"""

import os
import re
import json
import math
import logging
import pickle
import torch
import csv
from tqdm import tqdm
from torch.utils.data import Dataset
from PIL import Image, ImageFile, ImageOps
import numpy as np
from transformers import AutoTokenizer
from typing import Dict, List, Optional, Set, Tuple
import torchvision.transforms as T
from pathlib import Path

Image.MAX_IMAGE_PIXELS = None
ImageFile.LOAD_TRUNCATED_IMAGES = True

NARRATIVE_TYPES = {'narrative', 'story'}
logger = logging.getLogger(__name__)


class LetterboxSquare:
    """Pad a PIL image to a square while preserving aspect ratio (no squashing)."""

    def __init__(self, fill: Tuple[int, int, int] = (0, 0, 0)):
        self.fill = fill

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        if w == h:
            return img
        side = max(w, h)
        pad_left = (side - w) // 2
        pad_top = (side - h) // 2
        pad_right = side - w - pad_left
        pad_bottom = side - h - pad_top
        return ImageOps.expand(img, border=(pad_left, pad_top, pad_right, pad_bottom), fill=self.fill)


class Stage3PanelDatasetVLM(Dataset):
    """
    Stage 3 training dataset backed by VLM JSON output.

    Args:
        image_map:           Dict mapping canonical_id → absolute_image_path
                             (built from master manifest in train_stage3.py)
        vlm_cache_dir:       Root directory of locally cached VLM JSONs
                             (populated by sync_vlm_cache.py)
        pss_labels_path:     Path to PSS labels JSON (canonical_id → page_type)
        text_model_name:     HuggingFace tokenizer name for panel text
        max_text_length:     Token limit for panel text (truncated if longer)
        image_size:          Panel crop resize target (px)
        only_narrative:      If True, skip non-story/narrative pages
        max_panels_per_page: Maximum panels to use per page (pad/truncate)
        limit:               Cap total number of pages loaded (for smoke tests)
    """

    def __init__(self,
                 image_map: Dict[str, str],
                 vlm_cache_dir: str,
                 pss_labels_path: str,
                 text_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                 max_text_length: int = 256,
                 image_size: int = 224,
                 only_narrative: bool = True,
                 max_panels_per_page: int = 16,
                 limit: Optional[int] = None,
                 shuffle_seed: Optional[int] = 42,
                 preserve_aspect_ratio: bool = True,
                 exclude_canonical_ids: Optional[Set[str]] = None):

        self.image_map = image_map
        self.vlm_cache_dir = Path(vlm_cache_dir)
        self.text_model_name = text_model_name
        self.max_text_length = max_text_length
        self.image_size = image_size
        self.only_narrative = only_narrative
        self.max_panels_per_page = max_panels_per_page
        self.preserve_aspect_ratio = preserve_aspect_ratio
        self.exclude_canonical_ids = set(exclude_canonical_ids) if exclude_canonical_ids else set()

        self.tokenizer = AutoTokenizer.from_pretrained(text_model_name)
        transform_steps = []
        if preserve_aspect_ratio:
            transform_steps.append(LetterboxSquare(fill=(0, 0, 0)))
        transform_steps.extend([
            T.Resize((image_size, image_size)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        self.transform = T.Compose(transform_steps)

        # Build normalized reverse lookup: normalized_key → (canonical_id, image_path)
        # Used as fallback when PSS label keys differ from manifest canonical_ids
        self._image_map_norm: Dict[str, Tuple[str, str]] = {}
        for cid, path in image_map.items():
            self._image_map_norm[self._normalize_key(cid)] = (cid, path)

        print(f"Loading PSS labels: {pss_labels_path}")
        with open(pss_labels_path, 'r') as f:
            self.pss_labels = json.load(f)

        self.samples = self._build_index(limit, shuffle_seed)
        print(f"Stage3PanelDatasetVLM ready: {len(self.samples):,} samples.")

    def _scan_vlm_cache(self) -> set:
        """Walk vlm_cache_dir once and return a set of canonical_ids (no .json suffix).
        
        Result is cached to {vlm_cache_dir}/.cache_index.pkl so subsequent runs
        load in milliseconds instead of re-walking the directory tree.
        """
        cache_file = self.vlm_cache_dir / '.cache_index.pkl'
        if cache_file.exists():
            print(f"  Loading cache index from {cache_file} ...")
            with open(cache_file, 'rb') as f:
                cached = pickle.load(f)
            print(f"  Loaded {len(cached):,} entries from cache index.")
            return cached

        cached = set()
        root = self.vlm_cache_dir
        for dirpath, _, filenames in os.walk(root):
            for fname in filenames:
                if fname.endswith('.json'):
                    full = os.path.join(dirpath, fname)
                    # canonical_id = path relative to cache root, without .json
                    rel = os.path.relpath(full, root)
                    canonical_id = rel[:-5]  # strip .json
                    # Normalise to forward slashes regardless of OS
                    canonical_id = canonical_id.replace('\\', '/')
                    cached.add(canonical_id)

        print(f"  Saving cache index to {cache_file} ...")
        with open(cache_file, 'wb') as f:
            pickle.dump(cached, f)
        return cached

    @staticmethod
    def _normalize_key(cid: str) -> str:
        """Strip path prefixes, extensions, lowercase, unify separators."""
        for prefix in ["CalibreComics_extracted/", "CalibreComics_extracted_20251107/",
                       "CalibreComics_extracted\\", "amazon/"]:
            if cid.startswith(prefix):
                cid = cid[len(prefix):]
        cid = cid.lower()
        for ext in ('.jpg.png', '.png', '.jpg', '.jpeg'):
            if cid.endswith(ext):
                cid = cid[:-len(ext)]
                break
        return cid.replace('/', '_').replace('\\', '_').strip()

    def _build_index(self, limit: Optional[int] = None,
                     shuffle_seed: Optional[int] = None) -> List[Dict]:
        samples = []
        skipped_label = skipped_img = skipped_json = added = 0

        # Pre-build set of canonical_ids that have a VLM JSON — one directory
        # scan is vastly faster than 923K individual path.exists() calls.
        print(f"Scanning VLM cache: {self.vlm_cache_dir} ...")
        cached = self._scan_vlm_cache()
        print(f"  {len(cached):,} VLM JSONs found in cache.")

        # image_map comes from the manifest (built from real files), so presence
        # in image_map is sufficient — no need for per-file os.path.exists.
        image_map_norm_keys = set(self._image_map_norm.keys())

        print(f"Building index from {len(self.pss_labels):,} PSS label entries...")

        for cid, page_type in tqdm(self.pss_labels.items(), desc="Building index"):
            if self.only_narrative and page_type not in NARRATIVE_TYPES:
                skipped_label += 1
                continue

            # Resolve canonical_id and image path using in-memory sets (no disk I/O)
            img_path = self.image_map.get(cid)
            canonical_id = cid
            if not img_path:
                norm = self._normalize_key(cid)
                if norm in image_map_norm_keys:
                    canonical_id, img_path = self._image_map_norm[norm]

            if not img_path:
                skipped_img += 1
                continue

            if self.exclude_canonical_ids and (canonical_id in self.exclude_canonical_ids or cid in self.exclude_canonical_ids):
                skipped_json += 1
                continue

            # VLM JSON check against pre-scanned set (no per-file disk I/O)
            if canonical_id not in cached:
                skipped_json += 1
                if skipped_json <= 3:
                    print(f"[DEBUG] VLM JSON not in cache: {canonical_id}.json")
                continue

            samples.append({
                'canonical_id': canonical_id,
                'page_type': page_type,
                'image_path': img_path,
                'json_path': str(self.vlm_cache_dir / f"{canonical_id}.json"),
            })
            added += 1

        # Shuffle then limit — ensures representative sample across all publishers
        if shuffle_seed is not None:
            import random
            random.seed(shuffle_seed)
            random.shuffle(samples)
        if limit:
            samples = samples[:limit]

        print(
            f"\n--- Index Summary ---\n"
            f"  Added            : {added:,}\n"
            f"  Skipped (label)  : {skipped_label:,}\n"
            f"  Skipped (no img) : {skipped_img:,}\n"
            f"  Skipped (no JSON): {skipped_json:,}"
        )
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    @staticmethod
    def _panel_text(panel: Dict) -> str:
        """
        Schema-agnostic panel text extractor supporting BOTH:
        - Legacy VLM cache schema: description, text_content[{text}], characters
        - Integrated VLM prompt schema: caption, description, speakers[{character, dialogue, speech_type}], actions, key_elements
        """
        if not panel or not isinstance(panel, dict):
            return ''

        def to_str(v) -> str:
            if v is None:
                return ''
            if isinstance(v, list):
                return ' '.join(str(x).strip() for x in v if x)
            return str(v).strip()

        parts: List[str] = []

        caption = to_str(panel.get('caption'))
        if caption:
            parts.append(caption)

        desc = to_str(panel.get('description'))
        if desc and desc != caption:
            parts.append(desc)

        # Legacy schema: text_content = [{"text": ..., "type": ...}, ...]
        for tc in (panel.get('text_content') or []):
            if isinstance(tc, dict):
                t = to_str(tc.get('text'))
                if t:
                    parts.append(t)
            elif isinstance(tc, str) and tc.strip():
                parts.append(tc.strip())

        # Integrated schema: speakers = [{"character": ..., "dialogue": ..., "speech_type": ...}, ...]
        for sp in (panel.get('speakers') or []):
            if isinstance(sp, dict):
                dlg = to_str(sp.get('dialogue') or sp.get('text'))
                char = to_str(sp.get('character'))
                if dlg:
                    parts.append(f"{char}: {dlg}" if char else dlg)
            elif isinstance(sp, str) and sp.strip():
                parts.append(sp.strip())

        # Optional structured metadata (actions / characters) when present
        actions = to_str(panel.get('actions'))
        if actions:
            parts.append(f"Actions: {actions}")

        chars = to_str(panel.get('characters'))
        if chars:
            parts.append(f"Characters: {chars}")

        return ' '.join(parts)

    @staticmethod
    def _parse_panel_number(val, fallback: int) -> int:
        """Safely parse panel_number even if VLM emitted a string like '1' or '1a'."""
        if isinstance(val, (int, float)) and math.isfinite(val):
            return max(1, int(val))
        if isinstance(val, str):
            m = re.search(r'\d+', val)
            if m:
                return max(1, int(m.group(0)))
        return max(1, int(fallback))

    @staticmethod
    def _compute_comp_features(box_2d: List[float], panel_number: int,
                                max_panels: int) -> np.ndarray:
        """
        7-dim compositional feature vector (same shape as Stage3PanelDataset).

        box_2d: [y1, x1, y2, x2] in 0-1000 normalised space.
        Features: [aspect_ratio, rel_area, panel_num_norm, w_norm, h_norm, center_x, center_y]
        """
        y1, x1, y2, x2 = [float(v) for v in box_2d]
        w_norm = max(0.0, (x2 - x1) / 1000.0)
        h_norm = max(0.0, (y2 - y1) / 1000.0)
        aspect_ratio = min(w_norm / h_norm, 20.0) if h_norm > 1e-6 else 1.0
        rel_area = w_norm * h_norm
        center_x = (x1 + x2) / 2000.0
        center_y = (y1 + y2) / 2000.0
        pnum = Stage3PanelDatasetVLM._parse_panel_number(panel_number, 1)
        panel_num_norm = min(max((pnum - 1) / max(max_panels - 1, 1), 0.0), 1.0)
        return np.array(
            [aspect_ratio, rel_area, panel_num_norm, w_norm, h_norm, center_x, center_y],
            dtype=np.float32
        )

    def _load_page_data(self, json_path: str, image_path: str) -> Dict:
        """Parse VLM JSON + load page image, return panel crops + metadata."""
        _empty = {'panels': [], 'overall_summary': '', 'page_width': 100, 'page_height': 100}
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            page_image = Image.open(image_path).convert('RGB')
        except Exception as e:
            logger.warning(f"Failed to load page ({type(e).__name__}): json={json_path} img={image_path} | {e}")
            return _empty

        if not isinstance(data, dict):
            logger.warning(f"VLM JSON is not a dict (got {type(data).__name__}): {json_path}")
            return _empty

        pw, ph = page_image.size
        panels = data.get('panels') or []
        if isinstance(panels, dict):
            logger.warning(f"panels is a dict not a list in: {json_path}")
            panels = list(panels.values())
        if not isinstance(panels, list):
            logger.warning(f"panels is unexpected type {type(panels).__name__} in: {json_path}")
            panels = []
        raw_panels = panels[:self.max_panels_per_page]
        panel_data = []

        for p in raw_panels:
            try:
                if not isinstance(p, dict):
                    logger.debug(f"Non-dict panel entry ({type(p).__name__}) in: {json_path}")
                    continue
                box_2d = p.get('box_2d')
                if not isinstance(box_2d, (list, tuple)) or len(box_2d) != 4:
                    continue
                if any(v is None for v in box_2d):
                    continue
                y1, x1, y2, x2 = [float(v) for v in box_2d]
                if not all(math.isfinite(v) for v in (y1, x1, y2, x2)):
                    continue
                # Clamp to valid [0, 1000] normalized space
                y1, y2 = max(0.0, min(1000.0, y1)), max(0.0, min(1000.0, y2))
                x1, x2 = max(0.0, min(1000.0, x1)), max(0.0, min(1000.0, x2))
                px1 = max(0, int(x1 / 1000.0 * pw))
                py1 = max(0, int(y1 / 1000.0 * ph))
                px2 = min(pw, int(x2 / 1000.0 * pw))
                py2 = min(ph, int(y2 / 1000.0 * ph))
                if px2 <= px1 or py2 <= py1:
                    continue
                box_clean = [y1, x1, y2, x2]
                panel_num = self._parse_panel_number(p.get('panel_number'), len(panel_data) + 1)
                panel_data.append({
                    'image': page_image.crop((px1, py1, px2, py2)),
                    'text': self._panel_text(p),
                    'box_2d': box_clean,
                    'comp_feats': self._compute_comp_features(
                        box_clean, panel_num, self.max_panels_per_page
                    ),
                })
            except Exception as e:
                logger.warning(f"Panel parse error ({type(e).__name__}) in {json_path}: {e}")

        return {
            'panels': panel_data,
            'overall_summary': data.get('overall_summary') or '',
            'page_width': pw,
            'page_height': ph,
        }

    def __getitem__(self, idx: int) -> Dict:
        sample = self.samples[idx]
        page_data = self._load_page_data(sample['json_path'], sample['image_path'])
        panels = page_data['panels']

        if not panels:
            # Never fabricate a fake valid panel (panel_mask=True) on failed pages;
            # leave all slots masked False so training & Zarr pooling ignore them.
            return {
                'images': torch.zeros(self.max_panels_per_page, 3, self.image_size, self.image_size),
                'input_ids': torch.zeros(self.max_panels_per_page, self.max_text_length, dtype=torch.long),
                'attention_mask': torch.zeros(self.max_panels_per_page, self.max_text_length, dtype=torch.long),
                'comp_feats': torch.zeros(self.max_panels_per_page, 7),
                'panel_mask': torch.zeros(self.max_panels_per_page, dtype=torch.bool),
                'modality_mask': torch.zeros(self.max_panels_per_page, 3),
                'metadata': {
                    'canonical_id': sample['canonical_id'],
                    'num_panels': 0,
                    'overall_summary': page_data['overall_summary'],
                },
            }

        images, texts, comp_feats, modality_masks = [], [], [], []
        for p in panels:
            images.append(self.transform(p['image']))
            texts.append(p['text'])
            comp_feats.append(torch.from_numpy(p['comp_feats']))
            has_text = 1.0 if p['text'].strip() else 0.0
            modality_masks.append([1.0, has_text, 1.0])
        num_panels = len(panels)

        text_enc = self.tokenizer(
            texts, padding='max_length', truncation=True,
            max_length=self.max_text_length, return_tensors='pt'
        )
        images = torch.stack(images)
        input_ids = text_enc['input_ids']
        attention_mask = text_enc['attention_mask']
        comp_feats = torch.stack(comp_feats)
        modality_masks = torch.tensor(modality_masks)
        panel_mask = torch.ones(len(images), dtype=torch.bool)

        # Pad to max_panels_per_page
        n = len(images)
        if n < self.max_panels_per_page:
            pad = self.max_panels_per_page - n
            images = torch.cat([images, torch.zeros(pad, 3, self.image_size, self.image_size)])
            input_ids = torch.cat([input_ids, torch.zeros(pad, self.max_text_length, dtype=torch.long)])
            attention_mask = torch.cat([attention_mask, torch.zeros(pad, self.max_text_length, dtype=torch.long)])
            comp_feats = torch.cat([comp_feats, torch.zeros(pad, 7)])
            modality_masks = torch.cat([modality_masks, torch.zeros(pad, 3)])
            panel_mask = torch.cat([panel_mask, torch.zeros(pad, dtype=torch.bool)])

        return {
            'images': images,
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'comp_feats': comp_feats,
            'panel_mask': panel_mask,
            'modality_mask': modality_masks,
            'metadata': {
                'canonical_id': sample['canonical_id'],
                'num_panels': num_panels,
                'overall_summary': page_data['overall_summary'],
            },
        }


def collate_stage3(batch: List[Dict]) -> Dict:
    """Collate a list of dataset items into a batched dict."""
    return {
        k: torch.stack([s[k] for s in batch]) if torch.is_tensor(batch[0][k])
        else [s[k] for s in batch]
        for k in batch[0].keys()
    }
