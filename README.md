# StageManager — Multi-Stage Training Manager for PyTorch

A lightweight training stage manager that enables **stage-specific training logic** without manual epoch-range if/else chains. Different training stages can have different active modalities, loss weights, print/save behaviors — all configured in a single YAML config file.

## Why StageManager?

In real-world deep learning (especially multi-modal models), different training phases need different loss configurations:

| Phase | Active Modalities | Purpose |
|-------|-------------------|---------|
| Early | Query embedding only | Warm up text encoder |
| Middle | Visual modalities | Train visual feature extractors |
| Late  | All + alignment | Fine-tune with cross-modal alignment |

Without StageManager, you'd write fragile epoch-range checks:

```python
if epoch >= 1 and epoch <= 5:
    # compute e losses only
elif epoch >= 6 and epoch <= 10:
    # compute v and f losses
elif epoch >= 11 and epoch <= 15:
    # compute all losses
```

**With StageManager**, the training loop stays clean — it just asks:

```python
if stageManager.is_modal_enabled(epoch, 'v'):
    # compute v losses
```

## Project Structure

```
StageManager/
├── StageManager.py    # Core manager (self-contained, no external deps)
├── config.yaml        # Training stages, model, solver configuration
├── main.py            # Complete training pipeline (model, data, train, infer)
└── README.md          # This file
```

## Quick Start

```bash
# Train from scratch
python main.py

# Resume from checkpoint
python main.py --resume

# Run inference only
python main.py --inference
```

## How It Works

### 1. Define stages in `config.yaml`

```yaml
training_stages:
  - stage_name: "Stage 1 — Embedding Pretrain"
    NumberOfEpochs: 5
    enabled_modals:
      - e:
          video_queries_loss: 1.0
          frame_queries_loss: 0.5
    enable_print: true
    enable_save: false
```

Total epochs = sum of `NumberOfEpochs` across all stages. StageManager automatically converts these into cumulative epoch ranges.

### 2. Train with stage awareness

```python
# In training loop:
stageManager.initialize_loss_collection(epoch)
loss_dict = model(batch, cur_epoch=epoch)

# Submit losses
stageManager.accept_loss('e', 'video_queries_loss', loss_val, epoch)

# Compute weighted total
total_loss = stageManager.compute_total_loss(epoch)
total_loss.backward()
```

## StageManager API Reference

| Method | Description |
|--------|-------------|
| `epoch2StageIdx(epoch)` | Get current stage index for an epoch |
| `is_stage_start(epoch)` | Check if epoch is a stage boundary |
| `is_modal_enabled(epoch, modal)` | Check if a modality is active |
| `should_print(epoch)` | Whether to print detailed logs |
| `should_save(epoch)` | Whether to save checkpoints |
| `get_loss_coefficient(epoch, modal, loss)` | Get configured loss weight |
| `initialize_loss_collection(epoch)` | Start collecting losses for an epoch |
| `accept_loss(modal, loss, value, epoch)` | Submit a loss value |
| `compute_total_loss(epoch)` | Get weighted sum of all collected losses |
| `update_meters(meters, epoch)` | Update logging meters |
| `is_all_losses_collected()` | Check if all expected losses received |
| `get_missing_losses()` | List not-yet-received losses |

## Demo Config: 3-Stage Training

| Stage | Epochs | Modalities | Loss Weights | Print | Save |
|-------|--------|------------|--------------|-------|------|
| 1 — Embedding Pretrain | 1-5 | `e` | video_queries: 1.0, frame_queries: 0.5 | Yes | No |
| 2 — Visual Warmup | 6-10 | `v`, `f` | iou_bce: 2.0/1.0, Contrastive: 1.5/0.8 | No | Yes |
| 3 — Full Training | 11-15 | `e`, `v`, `f`, `vf` | Fine-tuned weights + alignment | Yes | Yes |

## Requirements

- Python 3.8+
- PyTorch 2.0+
- PyYAML
