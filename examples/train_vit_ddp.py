"""
Distributed Data Parallel (DDP) training script for ViT with Hyper-Connections.

Usage:
    Single node, multiple GPUs:
        torchrun --nproc_per_node=4 train_vit_ddp.py

    Multiple nodes:
        # Node 0:
        torchrun --nproc_per_node=4 --nnodes=2 --node_rank=0 --master_addr="192.168.1.1" --master_port=29500 train_vit_ddp.py
        # Node 1:
        torchrun --nproc_per_node=4 --nnodes=2 --node_rank=1 --master_addr="192.168.1.1" --master_port=29500 train_vit_ddp.py

    Or with CUDA_VISIBLE_DEVICES:
        CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 train_vit_ddp.py
"""

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torchvision import datasets, transforms
from tqdm import tqdm
import os
import argparse

from hyper_connections.vit import ViT


def setup_ddp():
    """Initialize distributed training environment."""
    # torchrun sets these environment variables automatically
    dist.init_process_group(backend='nccl')

    local_rank = int(os.environ['LOCAL_RANK'])
    global_rank = int(os.environ['RANK'])
    world_size = int(os.environ['WORLD_SIZE'])

    torch.cuda.set_device(local_rank)

    return local_rank, global_rank, world_size


def cleanup_ddp():
    """Clean up distributed training."""
    dist.destroy_process_group()


def get_dataloaders(batch_size, image_size, world_size, global_rank, num_workers=4):
    """Create train and validation dataloaders with DistributedSampler."""
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Load CIFAR-10 dataset
    train_dataset = datasets.CIFAR10(
        root='./data',
        train=True,
        download=True,
        transform=transform
    )
    val_dataset = datasets.CIFAR10(
        root='./data',
        train=False,
        download=True,
        transform=transform
    )

    # Create DistributedSampler for each dataset
    train_sampler = DistributedSampler(
        train_dataset,
        num_replicas=world_size,
        rank=global_rank,
        shuffle=True,
        drop_last=True
    )

    val_sampler = DistributedSampler(
        val_dataset,
        num_replicas=world_size,
        rank=global_rank,
        shuffle=False
    )

    # Create DataLoaders with DistributedSampler
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        sampler=val_sampler,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, val_loader, train_sampler, val_sampler


def train_epoch(model, train_loader, criterion, optimizer, device, global_rank, epoch, epochs):
    """Train for one epoch."""
    model.train()
    train_loss, correct, total = 0, 0, 0

    # Only show progress bar on rank 0
    if global_rank == 0:
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}')
    else:
        pbar = train_loader

    for imgs, labels in pbar:
        imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)

        # Update progress bar on rank 0
        if global_rank == 0:
            pbar.set_postfix({
                'loss': f'{train_loss/(pbar.n+1):.4f}',
                'acc': f'{100*correct/total:.2f}%'
            })

    # Gather metrics from all processes
    metrics = torch.tensor([train_loss, correct, total], device=device)
    dist.all_reduce(metrics, op=dist.ReduceOp.SUM)

    avg_loss = metrics[0].item() / len(train_loader) / dist.get_world_size()
    avg_acc = 100 * metrics[1].item() / metrics[2].item()

    return avg_loss, avg_acc


def validate(model, val_loader, device, global_rank):
    """Validate the model."""
    model.eval()
    val_correct, val_total = 0, 0

    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            outputs = model(imgs)
            val_correct += (outputs.argmax(dim=1) == labels).sum().item()
            val_total += labels.size(0)

    # Gather metrics from all processes
    metrics = torch.tensor([val_correct, val_total], device=device)
    dist.all_reduce(metrics, op=dist.ReduceOp.SUM)

    val_acc = 100 * metrics[0].item() / metrics[1].item()

    return val_acc


def main(args):
    """Main training function."""
    # Setup DDP
    local_rank, global_rank, world_size = setup_ddp()
    device = torch.device(f'cuda:{local_rank}')

    if global_rank == 0:
        print(f"Training with {world_size} GPUs")
        print(f"Batch size per GPU: {args.batch_size}")
        print(f"Effective batch size: {args.batch_size * world_size}")

    # Create dataloaders
    train_loader, val_loader, train_sampler, val_sampler = get_dataloaders(
        args.batch_size,
        args.image_size,
        world_size,
        global_rank,
        args.num_workers
    )

    # Create model
    model = ViT(
        image_size=args.image_size,
        patch_size=args.patch_size,
        num_classes=10,  # CIFAR-10 has 10 classes
        dim=args.dim,
        depth=args.depth,
        heads=args.heads,
        mlp_dim=args.mlp_dim,
        dropout=args.dropout,
        emb_dropout=args.emb_dropout,
        num_residual_streams=args.num_residual_streams,
        mhc_kwargs=dict(use_triton_sinkhorn=args.use_triton_sinkhorn)
    ).to(device)

    # Wrap model with DDP
    model = DDP(model, device_ids=[local_rank], output_device=local_rank)

    # Setup training
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # Training loop
    for epoch in range(args.epochs):
        # Set epoch for DistributedSampler (ensures different shuffling each epoch)
        train_sampler.set_epoch(epoch)

        # Train
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device, global_rank, epoch, args.epochs
        )

        # Validate
        val_acc = validate(model, val_loader, device, global_rank)

        # Step scheduler
        scheduler.step()

        # Print metrics on rank 0
        if global_rank == 0:
            print(f'Epoch {epoch+1}/{args.epochs}: '
                  f'Train Loss={train_loss:.4f}, '
                  f'Train Acc={train_acc:.2f}%, '
                  f'Val Acc={val_acc:.2f}%')

            # Save checkpoint
            if (epoch + 1) % args.save_every == 0:
                checkpoint = {
                    'epoch': epoch,
                    'model_state_dict': model.module.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'train_acc': train_acc,
                    'val_acc': val_acc,
                }
                os.makedirs('checkpoints', exist_ok=True)
                torch.save(checkpoint, f'checkpoints/vit_mhc_epoch_{epoch+1}.pt')
                print(f'Checkpoint saved: checkpoints/vit_mhc_epoch_{epoch+1}.pt')

    # Cleanup
    cleanup_ddp()

    if global_rank == 0:
        print("Training completed!")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='DDP Training for ViT with Hyper-Connections')

    # Data parameters
    parser.add_argument('--batch-size', type=int, default=64, help='Batch size per GPU')
    parser.add_argument('--num-workers', type=int, default=4, help='Number of data loading workers')
    parser.add_argument('--image-size', type=int, default=224, help='Input image size')

    # Model parameters
    parser.add_argument('--patch-size', type=int, default=16, help='Patch size')
    parser.add_argument('--dim', type=int, default=768, help='Model dimension')
    parser.add_argument('--depth', type=int, default=12, help='Number of transformer blocks')
    parser.add_argument('--heads', type=int, default=12, help='Number of attention heads')
    parser.add_argument('--mlp-dim', type=int, default=3072, help='MLP hidden dimension')
    parser.add_argument('--dropout', type=float, default=0.1, help='Dropout rate')
    parser.add_argument('--emb-dropout', type=float, default=0.1, help='Embedding dropout rate')
    parser.add_argument('--num-residual-streams', type=int, default=4, help='Number of residual streams')
    parser.add_argument('--use-triton-sinkhorn', action='store_true', help='Use Triton-optimized Sinkhorn')

    # Training parameters
    parser.add_argument('--epochs', type=int, default=10, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=3e-4, help='Learning rate')
    parser.add_argument('--weight-decay', type=float, default=0.05, help='Weight decay')
    parser.add_argument('--save-every', type=int, default=5, help='Save checkpoint every N epochs')

    args = parser.parse_args()

    main(args)
