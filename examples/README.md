# Training Examples

This directory contains training scripts for Vision Transformer with Hyper-Connections (mHC).

## Quick Start

**Single GPU:**
```bash
cd examples
python train_vit_single_gpu.py
```

**Multiple GPUs (DDP):**
```bash
cd examples
torchrun --nproc_per_node=4 train_vit_ddp.py
```

## Single GPU Training

The `train_vit_single_gpu.py` script provides a simple training example for single GPU.

### Usage

**Basic training:**
```bash
python train_vit_single_gpu.py
```

**With custom hyperparameters:**
```bash
python train_vit_single_gpu.py \
    --batch-size 128 \
    --epochs 20 \
    --lr 1e-4 \
    --num-residual-streams 8 \
    --use-triton-sinkhorn
```

**Example output:**
```
Using device: cuda
Model parameters: 86.57M
Epoch 1/10: 100%|██████████| 782/782 [01:23<00:00, 9.38it/s, loss=1.8234, acc=34.56%]
Epoch 1/10: Train Loss=1.8234, Train Acc=34.56%, Val Acc=42.18%
...
```

## Distributed Data Parallel (DDP) Training

The `train_vit_ddp.py` script provides a complete example of distributed training using PyTorch DDP.

### Quick Start

**Single node with 4 GPUs:**
```bash
cd examples
torchrun --nproc_per_node=4 train_vit_ddp.py
```

**With custom hyperparameters:**
```bash
torchrun --nproc_per_node=4 train_vit_ddp.py \
    --batch-size 32 \
    --epochs 20 \
    --lr 1e-4 \
    --num-residual-streams 8 \
    --use-triton-sinkhorn
```

**Using specific GPUs:**
```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 train_vit_ddp.py
```

### Multi-Node Training

**Node 0 (master):**
```bash
torchrun \
    --nproc_per_node=4 \
    --nnodes=2 \
    --node_rank=0 \
    --master_addr="192.168.1.1" \
    --master_port=29500 \
    train_vit_ddp.py
```

**Node 1:**
```bash
torchrun \
    --nproc_per_node=4 \
    --nnodes=2 \
    --node_rank=1 \
    --master_addr="192.168.1.1" \
    --master_port=29500 \
    train_vit_ddp.py
```

### Command Line Arguments

#### Data Parameters
- `--batch-size`: Batch size per GPU (default: 64)
- `--num-workers`: Number of data loading workers (default: 4)
- `--image-size`: Input image size (default: 224)

#### Model Parameters
- `--patch-size`: Patch size (default: 16)
- `--dim`: Model dimension (default: 768)
- `--depth`: Number of transformer blocks (default: 12)
- `--heads`: Number of attention heads (default: 12)
- `--mlp-dim`: MLP hidden dimension (default: 3072)
- `--dropout`: Dropout rate (default: 0.1)
- `--emb-dropout`: Embedding dropout rate (default: 0.1)
- `--num-residual-streams`: Number of residual streams for hyper-connections (default: 4)
- `--use-triton-sinkhorn`: Use Triton-optimized Sinkhorn algorithm (flag)

#### Training Parameters
- `--epochs`: Number of training epochs (default: 10)
- `--lr`: Learning rate (default: 3e-4)
- `--weight-decay`: Weight decay for AdamW optimizer (default: 0.05)
- `--save-every`: Save checkpoint every N epochs (default: 5)

### Features

The DDP training script includes:

1. **Proper DDP Setup**: Automatic process group initialization using `torchrun`
2. **DistributedSampler**: Ensures each GPU processes different data
3. **Synchronized Metrics**: Aggregates training/validation metrics across all GPUs
4. **Checkpoint Saving**: Saves model checkpoints periodically (only on rank 0)
5. **Efficient Data Loading**: Pin memory and multiple workers for fast data loading
6. **Progress Tracking**: tqdm progress bar on rank 0 only
7. **Proper Cleanup**: Destroys process group after training

### Performance Tips

1. **Batch Size**: The effective batch size is `batch_size * num_gpus`. Adjust accordingly.
2. **Learning Rate**: Scale learning rate linearly with effective batch size.
3. **Num Workers**: Set to 4-8 per GPU for optimal performance. Too many workers can cause CPU bottleneck.
4. **Triton Sinkhorn**: Use `--use-triton-sinkhorn` for faster mHC computation on NVIDIA GPUs.
5. **Mixed Precision**: Consider adding AMP (Automatic Mixed Precision) for faster training on modern GPUs.

### Dataset

The script uses CIFAR-10 by default. The dataset will be automatically downloaded to `./data` on the first run.

To use a different dataset, modify the `get_dataloaders` function in `train_vit_ddp.py`.

### Checkpoints

Checkpoints are saved to `checkpoints/` directory and include:
- Model state dict
- Optimizer state dict
- Scheduler state dict
- Training and validation accuracy
- Current epoch

To resume training from a checkpoint, you can load it using:
```python
checkpoint = torch.load('checkpoints/vit_mhc_epoch_10.pt')
model.load_state_dict(checkpoint['model_state_dict'])
optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
```

### Troubleshooting

**Out of Memory (OOM)**:
- Reduce `--batch-size`
- Reduce model size: `--dim`, `--depth`, `--mlp-dim`
- Reduce `--num-residual-streams`

**Slow Training**:
- Increase `--num-workers` (but not too high)
- Use `--use-triton-sinkhorn` for faster mHC
- Ensure pin_memory=True in DataLoader

**Multi-Node Issues**:
- Ensure all nodes can reach the master node IP
- Check firewall settings for the master port
- Verify all nodes have the same code version
- Use `NCCL_DEBUG=INFO` for detailed NCCL logs

### Example Output

```
Training with 4 GPUs
Batch size per GPU: 64
Effective batch size: 256
Epoch 1/10: 100%|██████████| 196/196 [00:45<00:00, 4.31it/s, loss=1.8234, acc=34.56%]
Epoch 1/10: Train Loss=1.8234, Train Acc=34.56%, Val Acc=42.18%
...
Checkpoint saved: checkpoints/vit_mhc_epoch_5.pt
...
Training completed!
```

## Single GPU vs DDP: When to Use Which?

### Use Single GPU (`train_vit_single_gpu.py`) when:
- You have only one GPU
- You're prototyping or debugging
- You want simpler code without distributed complexity
- Your dataset is small and trains quickly

### Use DDP (`train_vit_ddp.py`) when:
- You have multiple GPUs (2+)
- You need faster training with large datasets
- You want to scale to multiple nodes
- Your batch size benefits from larger effective batch sizes

### Performance Comparison

| Setup | GPUs | Batch/GPU | Effective Batch | Relative Speed |
|-------|------|-----------|-----------------|----------------|
| Single GPU | 1 | 64 | 64 | 1x |
| DDP | 2 | 64 | 128 | ~1.9x |
| DDP | 4 | 64 | 256 | ~3.7x |
| DDP | 8 | 64 | 512 | ~7.2x |

*Note: Actual speedup depends on model size, communication overhead, and hardware.*

## References

- **Hyper-Connections**: [arXiv:2409.19606](https://arxiv.org/abs/2409.19606)
- **Manifold-Constrained Hyper-Connections**: [arXiv:2512.24880](https://arxiv.org/abs/2512.24880)
- **PyTorch DDP**: [PyTorch Documentation](https://pytorch.org/tutorials/intermediate/ddp_tutorial.html)
