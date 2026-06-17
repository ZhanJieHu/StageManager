"""
main.py — StageManager Demo: Complete PyTorch Training Pipeline

This demonstrates a multi-stage training workflow using StageManager.
The model has multiple "modalities" (e, v, f) with separate loss terms.
StageManager controls which modalities and losses are active at each epoch,
enabling stage-specific training logic without manual if/else over epoch ranges.

Usage:
    python main.py                        # train from scratch
    python main.py --resume               # resume from latest checkpoint
    python main.py --inference            # run inference only
"""
import argparse
import copy
import json
import os
import time
import yaml
from pathlib import Path
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from StageManager import StageManager


# ============================================================
# 1. Model Definition
# ============================================================
class SimpleMultiModalModel(nn.Module):
    """
    A simplified multi-modal model that processes three modalities:
      - e (embedding / query): query-related losses
      - v (video / dynamic):  video-stream predictions
      - f (frame / static):   frame-stream predictions

    The StageManager drives which forward-pass branches execute
    and which losses are computed, depending on the current epoch.
    """

    def __init__(self, cfg):
        super().__init__()
        self.hidden_dim = cfg['MODEL']['hidden_dim']
        self.num_classes = cfg['MODEL']['num_classes']

        # Modality encoders
        self.e_encoder = nn.Linear(32, self.hidden_dim)
        self.v_encoder = nn.Linear(64, self.hidden_dim)
        self.f_encoder = nn.Linear(64, self.hidden_dim)

        # Shared decoder
        self.classifier = nn.Linear(self.hidden_dim, self.num_classes)

        # Cross-modal alignment projector
        self.align_proj = nn.Linear(self.hidden_dim, self.hidden_dim)

        # StageManager instance — controls training behavior per epoch
        self.stageManager = StageManager(
            training_stages=cfg['SOLVER']['training_stages'],
            test_stage=cfg['SOLVER']['test_stage'],
        )

    # ----- Forward pass with stage-controlled loss computation -----

    def forward(self, batch, cur_epoch=-1, training=True):
        """
        Args:
            batch: dict with keys 'e', 'v', 'f', 'label'
            cur_epoch: current epoch (-1 for inference)
            training: whether in training mode
        Returns:
            During training: dict of loss tensors (only enabled modalities)
            During inference: logits
        """
        e_in = batch['e']   # (B, 32)
        v_in = batch['v']   # (B, 64)
        f_in = batch['f']   # (B, 64)
        label = batch['label']

        outputs = {}

        # ---- Modality 'e': query embedding loss ----
        if not training or self.stageManager.is_modal_enabled(cur_epoch, 'e'):
            e_feat = self.e_encoder(e_in)                       # (B, hidden_dim)
            outputs['e_feat'] = e_feat

        # ---- Modality 'v': video-stream prediction ----
        if not training or self.stageManager.is_modal_enabled(cur_epoch, 'v'):
            v_feat = self.v_encoder(v_in)                       # (B, hidden_dim)
            outputs['v_feat'] = v_feat

        # ---- Modality 'f': frame-stream prediction ----
        if not training or self.stageManager.is_modal_enabled(cur_epoch, 'f'):
            f_feat = self.f_encoder(f_in)                       # (B, hidden_dim)
            outputs['f_feat'] = f_feat

        if not training:
            # Inference: combine available features and classify
            combined = torch.zeros(e_in.size(0), self.hidden_dim, device=e_in.device)
            count = 0
            for key in ('e_feat', 'v_feat', 'f_feat'):
                if key in outputs:
                    combined += outputs[key]
                    count += 1
            combined = combined / max(count, 1)
            logits = self.classifier(combined)
            return logits

        # ---- Training: compute stage-controlled losses ----
        losses = {}

        # Losses for modality 'e'
        if self.stageManager.is_modal_enabled(cur_epoch, 'e'):
            # video_queries_loss: MSE between e_feat and label embedding
            target_e = F.one_hot(label, self.hidden_dim).float()
            losses['e/video_queries_loss'] = F.mse_loss(outputs['e_feat'], target_e)

            # frame_queries_loss: cross-entropy after classifier
            e_logits = self.classifier(outputs['e_feat'])
            losses['e/frame_queries_loss'] = F.cross_entropy(e_logits, label)

        # Losses for modality 'v'
        if self.stageManager.is_modal_enabled(cur_epoch, 'v'):
            v_logits = self.classifier(outputs['v_feat'])
            losses['v/ContrastiveLoss'] = F.cross_entropy(v_logits, label)
            # iou_bce: BCE with smoothed targets (simulating IoU regression)
            v_conf = v_logits.softmax(dim=1).gather(1, label.unsqueeze(1)).squeeze()
            losses['v/iou_bce'] = F.binary_cross_entropy(v_conf, torch.ones_like(v_conf))

        # Losses for modality 'f'
        if self.stageManager.is_modal_enabled(cur_epoch, 'f'):
            f_logits = self.classifier(outputs['f_feat'])
            losses['f/ContrastiveLoss'] = F.cross_entropy(f_logits, label)
            f_conf = f_logits.softmax(dim=1).gather(1, label.unsqueeze(1)).squeeze()
            losses['f/iou_bce'] = F.binary_cross_entropy(f_conf, torch.ones_like(f_conf))

        # Cross-modal alignment (vf)
        if self.stageManager.is_modal_enabled(cur_epoch, 'vf'):
            v_proj = F.normalize(self.align_proj(outputs['v_feat']), dim=1)
            f_proj = F.normalize(self.align_proj(outputs['f_feat']), dim=1)
            losses['vf/clip_align'] = -torch.mean((v_proj * f_proj).sum(dim=1))
            losses['vf/Lclip_align'] = losses['vf/clip_align'] * 0.5

        return losses


# ============================================================
# 2. Data
# ============================================================
class SyntheticDataset(Dataset):
    """Synthetic multi-modal dataset."""

    def __init__(self, num_samples, num_classes, seed=42):
        super().__init__()
        rng = np.random.RandomState(seed)
        self.e = rng.randn(num_samples, 32).astype(np.float32)
        self.v = rng.randn(num_samples, 64).astype(np.float32)
        self.f = rng.randn(num_samples, 64).astype(np.float32)
        self.label = rng.randint(0, num_classes, size=num_samples).astype(np.int64)

    def __len__(self):
        return len(self.label)

    def __getitem__(self, idx):
        return {
            'e': torch.from_numpy(self.e[idx]),
            'v': torch.from_numpy(self.v[idx]),
            'f': torch.from_numpy(self.f[idx]),
            'label': torch.tensor(self.label[idx]),
        }


def build_dataloader(cfg, train=True):
    dataset = SyntheticDataset(
        num_samples=cfg['DATASETS']['train_size' if train else 'test_size'],
        num_classes=cfg['MODEL']['num_classes'],
        seed=42 if train else 7,
    )
    return DataLoader(
        dataset,
        batch_size=cfg['SOLVER']['BATCH_SIZE'],
        shuffle=train,
        num_workers=cfg['DATALOADER']['NUM_WORKERS'],
    )


# ============================================================
# 3. Training Logic — where StageManager shines
# ============================================================
class AverageMeter:
    """Simple meter for tracking running averages."""
    def __init__(self):
        self.data = {}

    def update(self, **kwargs):
        for k, v in kwargs.items():
            self.data[k] = v

    def __str__(self):
        return "  ".join(f"{k}: {v:.4f}" for k, v in self.data.items())


def train_one_epoch(model, loader, optimizer, epoch, device):
    """
    Train for one epoch using StageManager to control loss computation.

    KEY DEMONSTRATION: The training loop has NO epoch-range if/else.
    StageManager handles:
      - Which modalities are active this epoch (is_modal_enabled)
      - Which loss coefficients to apply (via compute_total_loss)
      - Whether to print (should_print)
      - Whether to save (should_save)
    """
    model.train()
    stage_manager = model.stageManager
    meters = AverageMeter()

    for batch_idx, batch in enumerate(loader):
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                 for k, v in batch.items()}

        optimizer.zero_grad()

        # Initialize fresh loss collection for this batch.
        # StageManager tracks which losses are expected this epoch
        # and ensures all are collected before compute_total_loss().
        stage_manager.initialize_loss_collection(epoch)

        # Forward: model internally uses stageManager.is_modal_enabled()
        # to decide which losses to compute.
        loss_dict = model(batch, cur_epoch=epoch, training=True)

        # Submit each loss to StageManager for collection
        for loss_key, loss_value in loss_dict.items():
            modal_name, loss_name = loss_key.split('/', 1)
            success, msg = stage_manager.accept_loss(modal_name, loss_name, loss_value, epoch)
            if not success:
                print(f"  [WARN] {msg}")

        # ---- Backward ----
        total_loss = stage_manager.compute_total_loss(epoch)
        total_loss.backward()

        # ---- Stage-controlled logging ----
        stage_manager.update_meters(meters, epoch)

        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()

    # Stage-controlled print
    if stage_manager.should_print(epoch):
        stage_idx = stage_manager.epoch2StageIdx(epoch)
        print(f"\n  [Stage {stage_idx}] Epoch {epoch} — {meters}")
    else:
        stage_idx = stage_manager.epoch2StageIdx(epoch)
        print(f"  Epoch {epoch:2d} | total_loss={meters.data.get('total_loss', 0):.4f} | stage={stage_idx}")


# ============================================================
# 4. Inference
# ============================================================
@torch.no_grad()
def inference(model, loader, device):
    """Run inference — model returns logits directly (no loss)."""
    model.eval()
    all_preds, all_labels = [], []

    for batch in loader:
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                 for k, v in batch.items()}
        logits = model(batch, cur_epoch=-1, training=False)
        preds = logits.argmax(dim=1)
        all_preds.append(preds.cpu())
        all_labels.append(batch['label'].cpu())

    preds = torch.cat(all_preds)
    labels = torch.cat(all_labels)
    acc = (preds == labels).float().mean().item()
    return acc


# ============================================================
# 5. Main
# ============================================================
def load_config(path="config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def save_checkpoint(model, optimizer, epoch, save_dir="checkpoints"):
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, f"epoch_{epoch}.pt")
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
    }, path)
    # Also save as latest
    latest = os.path.join(save_dir, "latest.pt")
    torch.save({'epoch': epoch, 'path': path}, latest)
    print(f"  [Checkpoint] Saved epoch {epoch} → {path}")


def load_latest_checkpoint(model, optimizer, save_dir="checkpoints"):
    latest_path = os.path.join(save_dir, "latest.pt")
    if not os.path.exists(latest_path):
        return 0
    meta = torch.load(latest_path, weights_only=True)
    checkpoint = torch.load(meta['path'], weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'])
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    print(f"  [Resume] Loaded checkpoint from epoch {checkpoint['epoch']}")
    return checkpoint['epoch']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume', action='store_true', help='Resume training')
    parser.add_argument('--inference', action='store_true', help='Run inference only')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}\n")

    # Load config
    cfg = load_config()
    max_epoch = cfg['SOLVER']['MAX_EPOCH']

    # Build model, optimizer, data
    model = SimpleMultiModalModel(cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['SOLVER']['LR'])
    train_loader = build_dataloader(cfg, train=True)
    test_loader = build_dataloader(cfg, train=False)

    start_epoch = 0
    if args.resume:
        start_epoch = load_latest_checkpoint(model, optimizer)

    print(f"{'='*60}")
    print(f"StageManager Demo: {max_epoch} epochs, {len(cfg['SOLVER']['training_stages'])} stages")
    for s in cfg['SOLVER']['training_stages']:
        modals = list(s['enabled_modals'][0].keys()) if s['enabled_modals'] else []
        print(f"  {s['stage_name']}: {s['NumberOfEpochs']} epochs, modals={modals}")
    print(f"{'='*60}\n")

    # ==================== Training Loop ====================
    if not args.inference:
        print(">>> Training\n")

        for epoch in range(start_epoch + 1, max_epoch + 1):
            # Stage start notification
            if model.stageManager.is_stage_start(epoch):
                stage_idx = model.stageManager.epoch2StageIdx(epoch)
                stage_cfg = model.stageManager.stages_meta[stage_idx]
                print(f"\n{'---'*15}")
                print(f"Stage {stage_idx}: {stage_cfg['stage_name']}")
                print(f"  Enabled modals: {[list(m.keys()) for m in stage_cfg['enabled_modals']]}")
                print(f"  Print: {stage_cfg.get('enable_print', False)}")
                print(f"{'---'*15}")

            # Train one epoch
            train_one_epoch(model, train_loader, optimizer, epoch, device)

            # Stage-controlled checkpoint
            if model.stageManager.should_save(epoch):
                save_checkpoint(model, optimizer, epoch)

        print(f"\n>>> Training complete.\n")

    # ==================== Inference ====================
    print(">>> Inference")
    if not args.inference:
        # Use the trained model
        pass
    else:
        load_latest_checkpoint(model, None)

    test_acc = inference(model, test_loader, device)
    print(f"  Test accuracy: {test_acc:.2%}")

    # Show what each stage contributed
    print(f"\n{'='*60}")
    print("StageManager Value Summary")
    print(f"{'='*60}")
    print("Without StageManager, you'd need manual epoch-range if/else chains")
    print("to control which losses are active. StageManager centralizes this")
    print("in config.yaml and provides a clean API:")
    print("  - stageManager.is_modal_enabled(epoch, modal)")
    print("  - stageManager.get_loss_coefficient(epoch, modal, loss)")
    print("  - stageManager.initialize_loss_collection() + accept_loss()")
    print("  - stageManager.compute_total_loss(epoch)")
    print("  - stageManager.should_print/save(epoch)")
    print("=" * 60)


if __name__ == "__main__":
    main()
