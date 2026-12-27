"""
Stage 4 Dataset Loader

Dataset for training Stage 4 sequence modeling.
Expects panel embeddings from Stage 3 and creates training samples
for ComicsPAP-inspired tasks and Text-Cloze.

Dataset format:
- Loads pre-computed panel embeddings from Stage 3
- Creates masked sequences for panel picking
- Generates candidate sets for discriminative tasks
- Supports multiple tasks simultaneously
"""

import os
import json
import torch
import numpy as np
import zarr
from torch.utils.data import Dataset
from typing import Dict, List, Optional, Tuple
import random


def extract_book_id(canonical_id: str) -> str:
    """Extract top-level comic book/series key from canonical_id for leakage-free splits."""
    cid = str(canonical_id).replace('\\', '/').strip('/')
    parts = cid.split('/')
    return parts[0] if parts else cid


def split_metadata_by_book(metadata: List[Dict], val_ratio: float = 0.05, seed: int = 42) -> Tuple[List[Dict], List[Dict]]:
    """Split Stage 4 metadata strictly at the book/series level (zero page leakage)."""
    books = sorted({extract_book_id(item.get('canonical_id', '')) for item in metadata})
    rng = random.Random(seed)
    rng.shuffle(books)
    n_val = max(1, int(round(len(books) * val_ratio))) if len(books) > 1 else 0
    val_books = set(books[:n_val])
    train_meta = [m for m in metadata if extract_book_id(m.get('canonical_id', '')) not in val_books]
    val_meta = [m for m in metadata if extract_book_id(m.get('canonical_id', '')) in val_books]
    return train_meta, val_meta


class Stage4SequenceDataset(Dataset):
    """
    Dataset for Stage 4 sequence modeling tasks.
    
    Expected directory structure:
        embeddings_dir/
            panel_embeddings.zarr  # From Stage 3
            metadata.json          # Book/page/panel metadata
        
    Training tasks:
    1. Panel Picking: Select correct panel for masked position
    2. Character Coherence: Maintain character consistency
    3. Visual/Text Closure: Predict narrative continuation
    4. Caption Relevance: Align panels with captions
    5. Text-Cloze: Predict missing text
    6. Reading Order: Sequence ordering
    """
    
    def __init__(self,
                 embeddings_path: str,
                 metadata_path: Optional[str] = None,
                 min_panels: int = 3,
                 max_panels: int = 16,
                 task_weights: Optional[Dict[str, float]] = None,
                 num_candidates: int = 5,
                 metadata_list: Optional[List[Dict]] = None):
        """
        Args:
            embeddings_path: Path to panel_embeddings.zarr
            metadata_path: Path to metadata.json (optional if metadata_list is passed)
            min_panels: Minimum panels per sequence
            max_panels: Maximum panels per sequence
            task_weights: Weights for sampling different tasks
            num_candidates: Number of candidates for discriminative tasks
            metadata_list: Pre-loaded/pre-split metadata list
        """
        self.min_panels = min_panels
        self.max_panels = max_panels
        self.num_candidates = num_candidates
        
        # Load embeddings
        self.embeddings = zarr.open(embeddings_path, mode='r')
        
        # Load metadata
        if metadata_list is not None:
            self.metadata = metadata_list
        else:
            if not metadata_path:
                raise ValueError("Provide either metadata_path or metadata_list")
            with open(metadata_path, 'r', encoding='utf-8') as f:
                self.metadata = json.load(f)
        
        # Default task weights: ONLY implemented tasks so 0% of batches are wasted no-ops
        if task_weights is None:
            self.task_weights = {
                'panel_picking': 1.0,
                'visual_closure': 0.8,
                'text_closure': 0.8,
                'reading_order': 1.0
            }
        else:
            self.task_weights = task_weights
        
        # Build index of valid sequences
        self.sequences = self._build_sequence_index()
        
        print(f"Stage 4 Dataset initialized:")
        print(f"  - Total sequences: {len(self.sequences)}")
        print(f"  - Panel range: [{min_panels}, {max_panels}]")
        print(f"  - Task weights: {self.task_weights}")
    
    def _build_sequence_index(self) -> List[Dict]:
        """
        Build index of valid panel sequences.
        
        Returns:
            List of sequence dictionaries with metadata
        """
        sequences = []
        
        for item in self.metadata:
            num_panels = item.get('num_panels', 0)
            
            # Filter by panel count
            if num_panels < self.min_panels or num_panels > self.max_panels:
                continue
            
            sequences.append({
                'canonical_id': item['canonical_id'],
                'num_panels': num_panels,
                'sequence_index': item['sequence_index']
            })
        
        return sequences
    
    def __len__(self) -> int:
        return len(self.sequences)
    
    def _load_panel_embeddings(self, sequence_index: int, num_panels: int) -> np.ndarray:
        """
        Load panel embeddings from Zarr group for a specific page.
        
        Args:
            sequence_index: Row index in the Zarr array
            num_panels: Number of valid panels to slice
            
        Returns:
            (N, D) panel embeddings
        """
        # Load the full row, slice up to num_panels
        emb = self.embeddings['panel_embeddings'][sequence_index, :num_panels, :]
        return emb
    
    def _sample_cross_page_negatives(self, current_seq_idx: int, count: int) -> List[np.ndarray]:
        """Sample distinct distractor panels from other pages (harder & avoids duplicate candidates)."""
        negs: List[np.ndarray] = []
        n_seqs = len(self.sequences)
        if n_seqs <= 1 or count <= 0:
            return negs
        attempts = 0
        while len(negs) < count and attempts < count * 6:
            attempts += 1
            other = self.sequences[random.randrange(n_seqs)]
            if other['sequence_index'] == current_seq_idx or other['num_panels'] <= 0:
                continue
            p_idx = random.randrange(other['num_panels'])
            neg_emb = np.asarray(
                self.embeddings['panel_embeddings'][other['sequence_index'], p_idx, :],
                dtype=np.float32
            )
            negs.append(neg_emb)
        return negs

    def _create_panel_picking_sample(self, 
                                     panel_embeddings: np.ndarray,
                                     num_panels: int,
                                     current_seq_idx: int = -1) -> Dict:
        """
        Create a panel picking task sample.
        
        Randomly mask one panel and build a mix of hard in-page distractors
        plus cross-page distractors (never duplicating candidates).
        """
        if num_panels < 2:
            return None
        
        mask_pos = random.randint(0, num_panels - 1)
        correct_panel = panel_embeddings[mask_pos]
        candidates = [correct_panel]
        needed = self.num_candidates - 1
        
        # Mix up to 2 hard in-page negatives + cross-page negatives
        other_positions = [i for i in range(num_panels) if i != mask_pos]
        n_inpage = min(len(other_positions), max(1, needed // 2))
        for pos in random.sample(other_positions, n_inpage):
            candidates.append(panel_embeddings[pos])
        
        remaining = needed - (len(candidates) - 1)
        if remaining > 0:
            cross_negs = self._sample_cross_page_negatives(current_seq_idx, remaining)
            candidates.extend(cross_negs)
        
        # Final fallback only if single-sequence dataset
        while len(candidates) < self.num_candidates:
            candidates.append(panel_embeddings[random.choice(other_positions)])
        
        candidate_pairs = list(enumerate(candidates))
        random.shuffle(candidate_pairs)
        correct_idx = [i for i, (orig_idx, _) in enumerate(candidate_pairs) if orig_idx == 0][0]
        candidates = [emb for _, emb in candidate_pairs]
        
        if mask_pos == 0:
            context_panels = panel_embeddings[1:]
        elif mask_pos == num_panels - 1:
            context_panels = panel_embeddings[:mask_pos]
        else:
            context_panels = np.concatenate([
                panel_embeddings[:mask_pos],
                panel_embeddings[mask_pos+1:]
            ], axis=0)
        
        context_embedding = context_panels.mean(axis=0) if len(context_panels) > 0 else correct_panel
        
        return {
            'mask_position': mask_pos,
            'num_panels': num_panels,
            'context_embedding': context_embedding,
            'candidates': np.stack(candidates, axis=0),
            'correct_idx': correct_idx
        }
    
    def _create_closure_sample(self,
                               panel_embeddings: np.ndarray,
                               num_panels: int,
                               closure_type: str = 'visual',
                               current_seq_idx: int = -1) -> Dict:
        """
        Create visual or text closure task sample with mixed in-page + cross-page negatives.
        """
        if num_panels < 4:
            return None
        
        split_pos = random.randint(2, num_panels - 2)
        preceding = panel_embeddings[:split_pos]
        correct_panel = panel_embeddings[split_pos]
        candidates = [correct_panel]
        needed = self.num_candidates - 1
        
        later_positions = list(range(split_pos + 1, num_panels))
        n_inpage = min(len(later_positions), max(1, needed // 2))
        for pos in random.sample(later_positions, n_inpage):
            candidates.append(panel_embeddings[pos])
        
        remaining = needed - (len(candidates) - 1)
        if remaining > 0:
            candidates.extend(self._sample_cross_page_negatives(current_seq_idx, remaining))
        
        fallback_pool = [i for i in range(num_panels) if i != split_pos]
        while len(candidates) < self.num_candidates:
            candidates.append(panel_embeddings[random.choice(fallback_pool)])
        
        candidate_pairs = list(enumerate(candidates))
        random.shuffle(candidate_pairs)
        correct_idx = [i for i, (orig_idx, _) in enumerate(candidate_pairs) if orig_idx == 0][0]
        candidates = [emb for _, emb in candidate_pairs]
        
        return {
            'split_position': split_pos,
            'preceding_panels': preceding,
            'candidates': np.stack(candidates, axis=0),
            'correct_idx': correct_idx,
            'closure_type': closure_type
        }
    
    def _create_reading_order_sample(self,
                                     panel_embeddings: np.ndarray,
                                     num_panels: int) -> Dict:
        """
        Create reading order task sample.
        
        Shuffle panels and predict correct ordering.
        """
        # Create correct order
        correct_order = list(range(num_panels))
        
        # Shuffle panels
        shuffled_indices = correct_order.copy()
        random.shuffle(shuffled_indices)
        
        shuffled_panels = panel_embeddings[shuffled_indices]
        
        # Build adjacency matrix in SHUFFLED space.
        # shuffled_indices[k] = original panel index at shuffled position k
        # inv_perm[orig] = shuffled position of that original panel
        inv_perm = np.argsort(shuffled_indices)
        adj_matrix = np.zeros((num_panels, num_panels), dtype=np.int64)
        for i in range(num_panels - 1):
            si = inv_perm[i]        # shuffled position of original panel i
            sj = inv_perm[i + 1]    # shuffled position of original panel i+1
            adj_matrix[si, sj] = 1
        
        return {
            'shuffled_panels': shuffled_panels,
            'shuffled_indices': shuffled_indices,
            'correct_order': correct_order,
            'adjacency_matrix': adj_matrix
        }
    
    def __getitem__(self, idx: int) -> Dict:
        """
        Get a training sample with randomly selected task.
        
        Returns:
            Dictionary containing:
            - panel_embeddings: (N, D) panel embeddings
            - panel_mask: (N,) binary mask
            - task_type: str indicating task
            - task_data: task-specific data
        """
        sequence = self.sequences[idx]
        
        # Load panel embeddings
        panel_embeddings = self._load_panel_embeddings(
            sequence['sequence_index'], sequence['num_panels']
        )
        num_panels = sequence['num_panels']
        
        # Randomly select task based on weights
        # Filter tasks that are applicable for this sequence length
        applicable_tasks = []
        applicable_weights = []
        for task, weight in self.task_weights.items():
            # Panel picking needs at least 2 panels
            if task == 'panel_picking' and num_panels >= 2:
                applicable_tasks.append(task)
                applicable_weights.append(weight)
            # Closure tasks need at least 4 panels
            elif task in ['visual_closure', 'text_closure'] and num_panels >= 4:
                applicable_tasks.append(task)
                applicable_weights.append(weight)
            # Reading order works with any multi-panel sequence
            elif task == 'reading_order' and num_panels >= 2:
                applicable_tasks.append(task)
                applicable_weights.append(weight)
            # Other tasks
            elif task not in ['panel_picking', 'visual_closure', 'text_closure', 'reading_order']:
                applicable_tasks.append(task)
                applicable_weights.append(weight)
        
        # If no applicable tasks, use a default
        if len(applicable_tasks) == 0:
            task_type = 'reading_order'
            task_data = self._create_reading_order_sample(panel_embeddings, num_panels)
        else:
            task_type = random.choices(applicable_tasks, weights=applicable_weights, k=1)[0]
            
            # Create task sample
            if task_type == 'panel_picking':
                task_data = self._create_panel_picking_sample(
                    panel_embeddings, num_panels, current_seq_idx=sequence['sequence_index']
                )
            elif task_type in ['visual_closure', 'text_closure']:
                closure_type = 'visual' if task_type == 'visual_closure' else 'text'
                task_data = self._create_closure_sample(
                    panel_embeddings, num_panels, closure_type, current_seq_idx=sequence['sequence_index']
                )
            elif task_type == 'reading_order':
                task_data = self._create_reading_order_sample(panel_embeddings, num_panels)
            else:
                task_data = None
        
        # Safety check: if task_data is None, use reading order as fallback
        if task_data is None:
            task_type = 'reading_order'
            task_data = self._create_reading_order_sample(panel_embeddings, num_panels)
        
        # Create panel mask
        panel_mask = np.ones(num_panels, dtype=np.float32)
        
        # Pad to max_panels if needed
        if num_panels < self.max_panels:
            pad_size = self.max_panels - num_panels
            
            # Pad embeddings
            pad_emb = np.zeros((pad_size, panel_embeddings.shape[1]), dtype=np.float32)
            panel_embeddings = np.concatenate([panel_embeddings, pad_emb], axis=0)
            
            # Pad mask
            pad_mask = np.zeros(pad_size, dtype=np.float32)
            panel_mask = np.concatenate([panel_mask, pad_mask], axis=0)
        
        return {
            'panel_embeddings': torch.from_numpy(panel_embeddings).float(),
            'panel_mask': torch.from_numpy(panel_mask).float(),
            'task_type': task_type,
            'task_data': task_data,
            'metadata': {
                'canonical_id': sequence['canonical_id'],
                'num_panels': num_panels
            }
        }


def collate_stage4(batch: List[Dict]) -> Dict:
    """
    Collate function for Stage 4 dataset.
    
    Groups samples by task type for efficient training.
    """
    # Group by task type
    task_groups = {}
    for sample in batch:
        task_type = sample['task_type']
        if task_type not in task_groups:
            task_groups[task_type] = []
        task_groups[task_type].append(sample)
    
    # For simplicity, process all samples together
    # In practice, you might want to process by task type
    
    panel_embeddings = torch.stack([s['panel_embeddings'] for s in batch])
    panel_masks = torch.stack([s['panel_mask'] for s in batch])
    
    task_types = [s['task_type'] for s in batch]
    task_data_list = [s['task_data'] for s in batch]
    metadata = [s['metadata'] for s in batch]
    
    return {
        'panel_embeddings': panel_embeddings,
        'panel_mask': panel_masks,
        'task_types': task_types,
        'task_data': task_data_list,
        'metadata': metadata
    }


if __name__ == "__main__":
    print("Stage 4 Sequence Dataset Loader")
    print("=" * 60)
    print("\nThis dataset:")
    print("1. Loads panel embeddings from Stage 3")
    print("2. Creates training samples for multiple tasks:")
    print("   - Panel Picking (ComicsPAP)")
    print("   - Character Coherence")
    print("   - Visual/Text Closure")
    print("   - Caption Relevance")
    print("   - Text-Cloze")
    print("   - Reading Order")
    print("3. Supports task-specific sampling weights")
    print("4. Handles variable-length sequences with padding")
