"""
Stage 3 Training Script — VLM-Backed

Identical to train_stage3.py but uses Stage3PanelDatasetVLM (VLM JSON output)
instead of Stage3PanelDataset (old OCR panel JSONs).

Key difference: --vlm_cache_dir replaces --s3_manifest + --json_root.
The VLM cache is populated by sync_vlm_cache.py before running this script.

Usage:
    python train_stage3_vlm.py \
        --manifest manifests/master_manifest_20251229.csv \
        --vlm_cache_dir /data/vlm_cache \
        --train_pss_labels train_pss.json \
        --val_pss_labels val_pss.json \
        --checkpoint_dir checkpoints/stage3_vlm \
        --freeze_backbones \
        --epochs 20 \
        --batch_size 8
"""

import os
import argparse
import json
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import wandb
from tqdm import tqdm
from pathlib import Path
import csv

from stage3_panel_features_framework import PanelFeatureExtractor
from stage3_dataset_vlm import Stage3PanelDatasetVLM, collate_stage3

logging.basicConfig(
    level=logging.WARNING,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    handlers=[
        logging.StreamHandler(),                          # console
        logging.FileHandler('stage3_vlm_errors.log'),    # file — survives worker crashes
    ]
)


# ============================================================================
# TRAINING OBJECTIVES  (unchanged from train_stage3.py)
# ============================================================================

class Stage3TrainingObjectives(nn.Module):
    def __init__(self, feature_dim=512, temperature=0.07):
        super().__init__()
        self.feature_dim = feature_dim
        self.temperature = temperature

        self.reconstruction_head = nn.Sequential(
            nn.Linear(feature_dim, feature_dim * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(feature_dim * 2, feature_dim)
        )

    def contrastive_loss(self, panel_embeddings, panel_mask):
        B, N, D = panel_embeddings.shape
        flat_embeddings = panel_embeddings.view(B * N, D)
        flat_mask = panel_mask.view(B * N)

        valid_embeddings = flat_embeddings[flat_mask]
        valid_embeddings = F.normalize(valid_embeddings, dim=-1)

        if valid_embeddings.shape[0] < 2:
            return torch.tensor(0.0, device=panel_embeddings.device)

        page_ids = torch.arange(B, device=panel_embeddings.device).unsqueeze(1).expand(B, N)
        valid_page_ids = page_ids.reshape(-1)[flat_mask]

        sim_matrix = torch.mm(valid_embeddings, valid_embeddings.t()) / self.temperature

        pos_mask = valid_page_ids.unsqueeze(0) == valid_page_ids.unsqueeze(1)
        eye = torch.eye(valid_embeddings.shape[0], device=panel_embeddings.device, dtype=torch.bool)
        pos_mask = pos_mask & ~eye

        if pos_mask.sum() == 0:
            return torch.tensor(0.0, device=panel_embeddings.device)

        sim_max, _ = torch.max(sim_matrix, dim=1, keepdim=True)
        sim_matrix = sim_matrix - sim_max.detach()
        exp_sim = torch.exp(sim_matrix) * (~eye).float()
        log_prob = sim_matrix - torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-6)
        has_pos = pos_mask.any(dim=1)
        if not has_pos.any():
            return torch.tensor(0.0, device=panel_embeddings.device)
        mean_log_prob_pos = (pos_mask[has_pos] * log_prob[has_pos]).sum(1) / pos_mask[has_pos].sum(1).float()
        return -mean_log_prob_pos.mean()

    def reconstruction_loss(self, panel_embeddings, panel_mask):
        B, N, D = panel_embeddings.shape
        losses = []
        for b in range(B):
            valid_panels = panel_embeddings[b][panel_mask[b]]
            if valid_panels.shape[0] < 2:
                continue
            mask_idx = torch.randint(0, valid_panels.shape[0], (1,)).item()
            context_mask = torch.ones(valid_panels.shape[0], dtype=torch.bool, device=valid_panels.device)
            context_mask[mask_idx] = False
            predicted = self.reconstruction_head(valid_panels[context_mask].mean(dim=0))
            losses.append(F.mse_loss(predicted, valid_panels[mask_idx]))
        if not losses:
            return torch.tensor(0.0, device=panel_embeddings.device)
        return torch.stack(losses).mean()

    def modality_alignment_loss(self, model, batch):
        B, N = batch['panel_mask'].shape
        device = batch['images'].device

        images = batch['images'].view(B * N, 3, batch['images'].shape[-2], batch['images'].shape[-1])
        input_ids = batch['input_ids'].view(B * N, -1)
        attention_mask = batch['attention_mask'].view(B * N, -1)
        panel_mask_flat = batch['panel_mask'].view(B * N)
        modality_mask_flat = batch['modality_mask'].view(B * N, 3)

        valid_mask = panel_mask_flat & (modality_mask_flat[:, 0] > 0) & (modality_mask_flat[:, 1] > 0)
        if valid_mask.sum() < 2:
            return torch.tensor(0.0, device=device)

        vision_emb = F.normalize(model.encode_image_only(images[valid_mask]), dim=-1)
        text_emb = F.normalize(model.encode_text_only(input_ids[valid_mask], attention_mask[valid_mask]), dim=-1)

        logits = torch.mm(vision_emb, text_emb.t()) / self.temperature
        labels = torch.arange(vision_emb.shape[0], device=device)
        # Symmetric InfoNCE (Image->Text and Text->Image)
        return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))


# ============================================================================
# TRAINING LOOP
# ============================================================================

class _SubsetView(torch.utils.data.Dataset):
    """Module-level dataset wrapper that remaps indices — must be at module level to pickle."""
    def __init__(self, ds, indices):
        self.ds = ds
        self.indices = indices
    def __len__(self):
        return len(self.indices)
    def __getitem__(self, i):
        return self.ds[self.indices[i]]


def _make_epoch_loader(dataset, epoch, batch_size, num_workers, start_batch=0, seed=42):
    """
    Build a DataLoader for one epoch with a reproducible per-epoch shuffle.
    If start_batch > 0, the sampler skips already-processed indices so resume
    picks up immediately without re-loading any skipped data.
    """
    rng = torch.Generator().manual_seed(seed * 1000 + epoch)
    all_indices = torch.randperm(len(dataset), generator=rng).tolist()

    # Slice off already-done portion
    remaining = all_indices[start_batch * batch_size:]
    subset = _SubsetView(dataset, remaining)
    return DataLoader(
        subset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_stage3, pin_memory=True
    ), len(all_indices) // batch_size  # total batches in full epoch


def train_epoch(model, objectives, dataloader, optimizer, device, epoch,
                start_batch=0, total_batches=None,
                save_every=0, checkpoint_dir=None, save_state_fn=None,
                contrastive_weight=0.1, reconstruction_weight=0.1,
                modality_alignment_weight=1.0):
    model.train()
    objectives.train()
    total_loss = 0.0
    total_align = 0.0
    total_contrast = 0.0
    total_recon = 0.0
    n_batches = 0
    displayed_total = total_batches or len(dataloader) + start_batch

    pbar = tqdm(dataloader, desc=f"Epoch {epoch}",
                initial=start_batch, total=displayed_total)

    for batch in pbar:
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        B, N = batch['panel_mask'].shape

        if batch['panel_mask'].sum().item() == 0:
            n_batches += 1
            continue

        model_batch = {
            'images': batch['images'].view(B * N, 3, batch['images'].shape[-2], batch['images'].shape[-1]),
            'input_ids': batch['input_ids'].view(B * N, -1),
            'attention_mask': batch['attention_mask'].view(B * N, -1),
            'comp_feats': batch['comp_feats'].view(B * N, -1),
            'modality_mask': batch['modality_mask'].view(B * N, 3)
        }

        panel_embeddings = model(model_batch).view(B, N, -1)
        l_contrast = objectives.contrastive_loss(panel_embeddings, batch['panel_mask']) if contrastive_weight > 0 else torch.tensor(0.0, device=device)
        l_recon = objectives.reconstruction_loss(panel_embeddings, batch['panel_mask']) if reconstruction_weight > 0 else torch.tensor(0.0, device=device)
        l_align = objectives.modality_alignment_loss(model, batch) if modality_alignment_weight > 0 else torch.tensor(0.0, device=device)
        loss = (contrastive_weight * l_contrast +
                reconstruction_weight * l_recon +
                modality_alignment_weight * l_align)

        if loss.grad_fn is None:
            n_batches += 1
            pbar.update(0)
            continue

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
        total_align += l_align.item()
        total_contrast += l_contrast.item()
        total_recon += l_recon.item()
        n_batches += 1
        pbar.set_postfix({
            'loss': f"{loss.item():.4f}",
            'align': f"{l_align.item():.3f}",
            'ctr': f"{l_contrast.item():.3f}",
        })

        # Mid-epoch checkpoint
        global_batch = start_batch + n_batches
        if save_every > 0 and checkpoint_dir and global_batch % save_every == 0:
            if save_state_fn:
                save_state_fn(epoch, global_batch, total_loss / n_batches)

    denom = max(n_batches, 1)
    return {
        'loss': total_loss / denom,
        'align_loss': total_align / denom,
        'contrastive_loss': total_contrast / denom,
        'reconstruction_loss': total_recon / denom,
    }


@torch.no_grad()
def validate(model, objectives, dataloader, device,
             contrastive_weight=0.1, reconstruction_weight=0.1,
             modality_alignment_weight=1.0):
    model.eval()
    total_loss = 0.0
    total_align = 0.0
    total_contrast = 0.0
    total_recon = 0.0
    n_valid = 0
    for batch in tqdm(dataloader, desc="Validation"):
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        B, N = batch['panel_mask'].shape
        if batch['panel_mask'].sum().item() == 0:
            continue
        model_batch = {
            'images': batch['images'].view(B * N, 3, batch['images'].shape[-2], batch['images'].shape[-1]),
            'input_ids': batch['input_ids'].view(B * N, -1),
            'attention_mask': batch['attention_mask'].view(B * N, -1),
            'comp_feats': batch['comp_feats'].view(B * N, -1),
            'modality_mask': batch['modality_mask'].view(B * N, 3)
        }
        panel_embeddings = model(model_batch).view(B, N, -1)
        l_contrast = objectives.contrastive_loss(panel_embeddings, batch['panel_mask']) if contrastive_weight > 0 else torch.tensor(0.0, device=device)
        l_recon = objectives.reconstruction_loss(panel_embeddings, batch['panel_mask']) if reconstruction_weight > 0 else torch.tensor(0.0, device=device)
        l_align = objectives.modality_alignment_loss(model, batch) if modality_alignment_weight > 0 else torch.tensor(0.0, device=device)
        loss = (contrastive_weight * l_contrast +
                reconstruction_weight * l_recon +
                modality_alignment_weight * l_align)
        total_loss += loss.item()
        total_align += l_align.item()
        total_contrast += l_contrast.item()
        total_recon += l_recon.item()
        n_valid += 1
    denom = max(n_valid, 1)
    return {
        'loss': total_loss / denom,
        'align_loss': total_align / denom,
        'contrastive_loss': total_contrast / denom,
        'reconstruction_loss': total_recon / denom,
    }


# ============================================================================
# MAIN
# ============================================================================

def _find_latest_checkpoint(checkpoint_dir: str):
    """Return the checkpoint file with the highest epoch number, or None."""
    import glob as _glob

    # Find highest (epoch, batch) checkpoint — handles both end-of-epoch and mid-epoch
    epoch_ckpts = _glob.glob(str(Path(checkpoint_dir) / 'checkpoint_vlm_epoch_*.pt'))
    best = None
    best_key = (-1, -1)
    for f in epoch_ckpts:
        stem = Path(f).stem  # e.g. checkpoint_vlm_epoch_3  or checkpoint_vlm_epoch_3_batch_5000
        parts = stem.split('_')
        try:
            epoch_num = int(parts[parts.index('epoch') + 1])
            batch_num = int(parts[parts.index('batch') + 1]) if 'batch' in parts else float('inf')
        except (ValueError, IndexError):
            continue
        if (epoch_num, batch_num) > best_key:
            best_key = (epoch_num, batch_num)
            best = f
    return best


def main(args):
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    if args.use_wandb:
        wandb.init(project="comic-analysis-stage3-vlm", name=args.run_name, config=vars(args))

    # Build image_map from master manifest (canonical_id → absolute_image_path)
    print(f"Loading master manifest: {args.manifest}")
    image_map = {}
    with open(args.manifest, 'r', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            image_map[row['canonical_id']] = row['absolute_image_path']
    print(f"  {len(image_map):,} image paths loaded")

    train_dataset = Stage3PanelDatasetVLM(
        image_map=image_map,
        vlm_cache_dir=args.vlm_cache_dir,
        pss_labels_path=args.train_pss_labels,
        max_text_length=args.max_text_length,
        image_size=args.image_size,
        max_panels_per_page=args.max_panels,
        limit=args.limit,
        shuffle_seed=args.shuffle_seed,
        preserve_aspect_ratio=not args.no_letterbox,
    )

    val_labels = args.val_pss_labels if args.val_pss_labels else args.train_pss_labels
    val_limit = args.limit // 5 if args.limit else None

    val_dataset = Stage3PanelDatasetVLM(
        image_map=image_map,
        vlm_cache_dir=args.vlm_cache_dir,
        pss_labels_path=val_labels,
        max_text_length=args.max_text_length,
        image_size=args.image_size,
        max_panels_per_page=args.max_panels,
        limit=val_limit,
        preserve_aspect_ratio=not args.no_letterbox,
    )

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, collate_fn=collate_stage3, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=collate_stage3, pin_memory=True
    )

    ckpt_dir = Path(args.checkpoint_dir)
    model = PanelFeatureExtractor(
        visual_backbone=args.visual_backbone,
        visual_fusion=args.visual_fusion,
        feature_dim=args.feature_dim,
        freeze_backbones=args.freeze_backbones
    ).to(device)

    objectives = Stage3TrainingObjectives(feature_dim=args.feature_dim).to(device)
    optimizer = AdamW(
        list(model.parameters()) + list(objectives.parameters()),
        lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.01)

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_val_loss = float('inf')
    start_epoch = 1
    start_batch = 0  # batch offset within start_epoch (for mid-epoch resume)

    # Resume from latest checkpoint if --resume is set
    if args.resume:
        ckpt_path = _find_latest_checkpoint(args.checkpoint_dir)
        if ckpt_path:
            print(f"Resuming from: {ckpt_path}")
            ckpt = torch.load(ckpt_path, map_location=device)
            model.load_state_dict(ckpt['model_state_dict'])
            optimizer.load_state_dict(ckpt['optimizer_state_dict'])
            scheduler.load_state_dict(ckpt['scheduler_state_dict'])
            start_epoch = ckpt['epoch']
            start_batch = ckpt.get('batch', 0)
            best_val_loss = ckpt.get('best_val_loss', float('inf'))
            if start_batch == 0:
                start_epoch += 1  # completed epoch checkpoint — move to next
                print(f"  Completed epoch {ckpt['epoch']} | Val {ckpt.get('val_loss', '?'):.4f} | Starting epoch {start_epoch}")
            else:
                print(f"  Mid-epoch resume: epoch {start_epoch}, batch {start_batch:,} | Starting from batch {start_batch:,}")
        else:
            print("No checkpoint found — starting from scratch.")

    def save_checkpoint(epoch, batch, loss, val_loss=None):
        """Save state. batch=0 means end-of-epoch."""
        if batch == 0:
            fname = ckpt_dir / f'checkpoint_vlm_epoch_{epoch}.pt'
        else:
            fname = ckpt_dir / f'checkpoint_vlm_epoch_{epoch}_batch_{batch}.pt'
        torch.save({
            'epoch': epoch,
            'batch': batch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'train_loss': loss,
            'val_loss': val_loss,
            'best_val_loss': best_val_loss,
        }, fname)
        # Clean up older mid-epoch checkpoints for this epoch (keep only latest)
        if batch > 0:
            import glob as _g
            for old in _g.glob(str(ckpt_dir / f'checkpoint_vlm_epoch_{epoch}_batch_*.pt')):
                if old != str(fname):
                    Path(old).unlink(missing_ok=True)
        # Keep only last 2 end-of-epoch checkpoints
        if batch == 0:
            import glob as _g
            epoch_ckpts = sorted(_g.glob(str(ckpt_dir / 'checkpoint_vlm_epoch_[0-9]*.pt')),
                                 key=lambda p: int(Path(p).stem.split('_')[-1]))
            for old in epoch_ckpts[:-2]:
                Path(old).unlink(missing_ok=True)

    for epoch in range(start_epoch, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")

        # Build epoch loader with reproducible shuffle (enables mid-epoch resume)
        epoch_loader, total_batches = _make_epoch_loader(
            train_dataset, epoch, args.batch_size, args.num_workers,
            start_batch=start_batch if epoch == start_epoch else 0,
            seed=args.shuffle_seed
        )

        train_metrics = train_epoch(
            model, objectives, epoch_loader, optimizer, device, epoch,
            start_batch=start_batch if epoch == start_epoch else 0,
            total_batches=total_batches,
            save_every=args.save_every_n_batches,
            checkpoint_dir=str(ckpt_dir),
            save_state_fn=lambda e, b, l: save_checkpoint(e, b, l),
            contrastive_weight=args.contrastive_weight,
            reconstruction_weight=args.reconstruction_weight,
            modality_alignment_weight=args.modality_alignment_weight,
        )
        start_batch = 0  # only applies to first resumed epoch

        val_metrics = validate(
            model, objectives, val_loader, device,
            contrastive_weight=args.contrastive_weight,
            reconstruction_weight=args.reconstruction_weight,
            modality_alignment_weight=args.modality_alignment_weight,
        )
        scheduler.step()

        print(
            f"Train Loss: {train_metrics['loss']:.4f} "
            f"(align={train_metrics['align_loss']:.4f}, ctr={train_metrics['contrastive_loss']:.4f}, rec={train_metrics['reconstruction_loss']:.4f}) | "
            f"Val Loss: {val_metrics['loss']:.4f} "
            f"(align={val_metrics['align_loss']:.4f}, ctr={val_metrics['contrastive_loss']:.4f}, rec={val_metrics['reconstruction_loss']:.4f})"
        )

        if args.use_wandb:
            wandb.log({
                'train_loss': train_metrics['loss'],
                'train_align_loss': train_metrics['align_loss'],
                'train_contrastive_loss': train_metrics['contrastive_loss'],
                'train_reconstruction_loss': train_metrics['reconstruction_loss'],
                'val_loss': val_metrics['loss'],
                'val_align_loss': val_metrics['align_loss'],
                'val_contrastive_loss': val_metrics['contrastive_loss'],
                'val_reconstruction_loss': val_metrics['reconstruction_loss'],
                'epoch': epoch,
            })

        if val_metrics['loss'] < best_val_loss:
            best_val_loss = val_metrics['loss']
            torch.save(model.state_dict(), ckpt_dir / 'best_model_vlm.pt')
            print("  ✅ Saved best model.")

        # End-of-epoch checkpoint (batch=0 signals completed epoch)
        save_checkpoint(epoch, 0, train_metrics['loss'], val_metrics['loss'])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stage 3 Training — VLM-Backed")

    # Data
    parser.add_argument('--manifest', type=str, required=True,
                        help="Master manifest CSV (has canonical_id + absolute_image_path columns)")
    parser.add_argument('--vlm_cache_dir', type=str, required=True,
                        help="Local root dir of VLM JSONs from sync_vlm_cache.py")
    parser.add_argument('--train_pss_labels', type=str, required=True,
                        help="PSS labels JSON for training pages")
    parser.add_argument('--val_pss_labels', type=str,
                        help="PSS labels JSON for validation pages (optional; uses train if omitted)")
    parser.add_argument('--limit', type=int, default=None,
                        help="Limit pages loaded — shuffled first so sample is representative")
    parser.add_argument('--shuffle_seed', type=int, default=42,
                        help="Random seed for index shuffle before limit (default: 42)")

    # Model
    parser.add_argument('--visual_backbone', type=str, default='both',
                        choices=['siglip', 'resnet', 'both'])
    parser.add_argument('--visual_fusion', type=str, default='attention')
    parser.add_argument('--feature_dim', type=int, default=512)
    parser.add_argument('--freeze_backbones', action='store_true')
    parser.add_argument('--image_size', type=int, default=224)
    parser.add_argument('--max_panels', type=int, default=16)
    parser.add_argument('--max_text_length', type=int, default=256)
    parser.add_argument('--no_letterbox', action='store_true',
                        help="Disable aspect-ratio-preserving letterbox padding")

    # Loss weights (default prioritizes symmetric image-text alignment over page-level collapse)
    parser.add_argument('--modality_alignment_weight', type=float, default=1.0)
    parser.add_argument('--contrastive_weight', type=float, default=0.1)
    parser.add_argument('--reconstruction_weight', type=float, default=0.1)

    # Training
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=0.01)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--checkpoint_dir', type=str, default='./checkpoints/stage3_vlm')
    parser.add_argument('--resume', action='store_true',
                        help="Resume from latest checkpoint in --checkpoint_dir")
    parser.add_argument('--save_every_n_batches', type=int, default=5000,
                        help="Save mid-epoch checkpoint every N batches (default: 5000 ≈ every ~1.5h)")
    parser.add_argument('--use_wandb', action='store_true')
    parser.add_argument('--run_name', type=str, default='stage3_vlm_run')

    args = parser.parse_args()
    main(args)
