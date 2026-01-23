"""
Single GPU training script for ViT with Hyper-Connections.

Usage:
    python train_vit_single_gpu.py
    python train_vit_single_gpu.py --batch-size 128 --epochs 20
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm
import os
import argparse

from hyper_connections.vit import ViT


def get_dataloaders(batch_size, image_size, num_workers=4):
    """Create train and validation dataloaders."""
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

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

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, val_loader


def train_epoch(model, train_loader, criterion, optimizer, device, epoch, epochs):
    """Train for one epoch."""
    model.train()
    train_loss, correct, total = 0, 0, 0

    pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}')
    for imgs, labels in pbar:
        imgs, labels = imgs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)

        pbar.set_postfix({
            'loss': f'{train_loss/(pbar.n+1):.4f}',
            'acc': f'{100*correct/total:.2f}%'
        })

    avg_loss = train_loss / len(train_loader)
    avg_acc = 100 * correct / total

    return avg_loss, avg_acc


def validate(model, val_loader, device):
    """Validate the model."""
    model.eval()
    val_correct, val_total = 0, 0

    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            val_correct += (outputs.argmax(dim=1) == labels).sum().item()
            val_total += labels.size(0)

    val_acc = 100 * val_correct / val_total
    return val_acc


def main(args):
    """Main training function."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Create dataloaders
    train_loader, val_loader = get_dataloaders(
        args.batch_size,
        args.image_size,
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

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    # Setup training
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # Training loop
    for epoch in range(args.epochs):
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device, epoch, args.epochs
        )

        val_acc = validate(model, val_loader, device)

        scheduler.step()

        print(f'Epoch {epoch+1}/{args.epochs}: '
              f'Train Loss={train_loss:.4f}, '
              f'Train Acc={train_acc:.2f}%, '
              f'Val Acc={val_acc:.2f}%')

        # Save checkpoint
        if (epoch + 1) % args.save_every == 0:
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'train_acc': train_acc,
                'val_acc': val_acc,
            }
            os.makedirs('checkpoints', exist_ok=True)
            torch.save(checkpoint, f'checkpoints/vit_mhc_epoch_{epoch+1}.pt')
            print(f'Checkpoint saved: checkpoints/vit_mhc_epoch_{epoch+1}.pt')

    print("Training completed!")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Single GPU Training for ViT with Hyper-Connections')

    # Data parameters
    parser.add_argument('--batch-size', type=int, default=64, help='Batch size')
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
