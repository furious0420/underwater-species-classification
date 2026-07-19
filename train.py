import os
import sys
# Force import datasets first to resolve Windows DLL conflict with torchvision
import datasets
# Ensure the root directory is in python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from models.underwater_net import UnderwaterClassifier
from utils.dataset import get_dataloaders
from utils.visualize import save_visualizations



def main():
    parser = argparse.ArgumentParser(description="Underwater Species Classification & Image Enhancement")
    parser.add_argument("--epochs", type=int, default=25, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for training")
    parser.add_argument("--lr", type=float, default=0.01, help="Learning rate")
    parser.add_argument("--channels", type=int, default=16, help="Intermediate channels in Enhancement Frontend")
    parser.add_argument("--pretrained", type=bool, default=True, help="Load pretrained weights for backbone")
    parser.add_argument("--save_dir", type=str, default="runs", help="Directory to save checkpoints and logs")
    parser.add_argument("--num_workers", type=int, default=0, help="Number of data loader workers")
    parser.add_argument("--resume", action="store_true", help="Resume training from best_model.pth if exists")
    args = parser.parse_args()
    
    os.makedirs(args.save_dir, exist_ok=True)
    
    # Device configuration (prioritize GPU if available for faster iteration)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load dataloaders
    train_loader, val_loader, class_names = get_dataloaders(
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )
    num_classes = len(class_names)
    print(f"Loaded dataset with {num_classes} classes: {class_names}")
    
    # Initialize the combined dual-output model
    model = UnderwaterClassifier(
        num_classes=num_classes,
        pretrained=args.pretrained,
        channels=args.channels
    ).to(device)
    
    # Loss Function (CrossEntropy is standard for classification)
    criterion = nn.CrossEntropyLoss()
    
    # Optimizer (SGD with momentum generalizes better for backbone fine-tuning)
    optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=1e-4)
    
    # Cosine Annealing Learning Rate Scheduler to decay learning rate smoothly to zero
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    
    start_epoch = 1
    best_val_acc = -1.0
    
    # Optionally resume from checkpoint
    if args.resume:
        checkpoint_path = os.path.join(args.save_dir, "best_model.pth")
        if os.path.exists(checkpoint_path):
            print(f"Resuming training from checkpoint: {checkpoint_path}")
            checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
            model.load_state_dict(checkpoint["model_state_dict"])
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            start_epoch = checkpoint["epoch"] + 1
            best_val_acc = checkpoint["val_acc"]
            print(f"Loaded checkpoint at epoch {checkpoint['epoch']} with Val Acc: {best_val_acc:.4f}")
            # Align scheduler epoch state
            for _ in range(checkpoint["epoch"]):
                scheduler.step()
                
    # Training and Validation loops
    for epoch in range(start_epoch, args.epochs + 1):
        print(f"\n================ Epoch {epoch}/{args.epochs} ================")
        
        # ---------------- TRAINING PHASE ----------------
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        pbar = tqdm(train_loader, desc=f"Train Epoch {epoch}")
        for hazy_images, labels in pbar:
            hazy_images = hazy_images.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            
            # Forward pass: unpacks the dual-output tuple
            clean_images, predictions = model(hazy_images)
            
            # Compute classification loss
            loss = criterion(predictions, labels)
            
            # Backward pass & Optimize (updates both frontend and backbone parameters)
            loss.backward()
            optimizer.step()
            
            # Accumulate metrics
            train_loss += loss.item() * hazy_images.size(0)
            _, preds = torch.max(predictions, 1)
            train_correct += (preds == labels).sum().item()
            train_total += hazy_images.size(0)
            
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})
            
        epoch_train_loss = train_loss / train_total
        epoch_train_acc = train_correct / train_total
        
        # ---------------- VALIDATION PHASE ----------------
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_correct_top3 = 0
        val_total = 0
        
        # Local variables to cache one batch of validation inputs/outputs for visualization
        vis_hazy = None
        vis_clean = None
        vis_labels = None
        vis_preds = None
        
        with torch.no_grad():
            for hazy_images, labels in tqdm(val_loader, desc=f"Val Epoch {epoch}"):
                hazy_images = hazy_images.to(device)
                labels = labels.to(device)
                
                # Forward pass
                clean_images, predictions = model(hazy_images)
                loss = criterion(predictions, labels)
                
                # Accumulate metrics
                val_loss += loss.item() * hazy_images.size(0)
                _, preds = torch.max(predictions, 1)
                val_correct += (preds == labels).sum().item()
                
                # Compute Top-3 correctness
                _, pred_top3 = predictions.topk(3, 1, True, True)
                val_correct_top3 += (pred_top3 == labels.view(-1, 1)).any(dim=1).sum().item()
                
                val_total += hazy_images.size(0)
                
                # Keep the first batch of validation images to save as a comparison plot
                if vis_hazy is None:
                    vis_hazy = hazy_images.cpu()
                    vis_clean = clean_images.cpu()
                    vis_labels = labels.cpu().numpy()
                    vis_preds = preds.cpu().numpy()
                    
        epoch_val_loss = val_loss / val_total
        epoch_val_acc = val_correct / val_total
        epoch_val_acc_top3 = val_correct_top3 / val_total
        
        print(f"\nEpoch {epoch} Summary:")
        print(f"  Train Loss: {epoch_train_loss:.4f} | Train Acc: {epoch_train_acc:.4f}")
        print(f"  Val Loss:   {epoch_val_loss:.4f} | Val Acc:   {epoch_val_acc:.4f} | Val Top-3 Acc: {epoch_val_acc_top3:.4f}")
        
        # Save side-by-side visualization
        if vis_hazy is not None:
            save_visualizations(
                hazy_imgs=vis_hazy,
                clean_imgs=vis_clean,
                labels=vis_labels,
                preds=vis_preds,
                class_names=class_names,
                epoch=epoch,
                phase="val",
                output_dir=os.path.join(args.save_dir, "visualizations")
            )
            
        # ---------------- SAVE BEST CHECKPOINT ----------------
        if epoch_val_acc > best_val_acc:
            best_val_acc = epoch_val_acc
            checkpoint_path = os.path.join(args.save_dir, "best_model.pth")
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_acc": best_val_acc,
                "class_names": class_names
            }, checkpoint_path)
            print(f"--> Saved new best checkpoint at: {checkpoint_path} (Val Acc: {best_val_acc:.4f})")
            
        # Step the learning rate scheduler at the end of every epoch
        scheduler.step()

if __name__ == "__main__":
    main()
