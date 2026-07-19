import os
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

def save_visualizations(hazy_imgs, clean_imgs, labels, preds, class_names, epoch, phase="val", output_dir="runs/visualizations", num_images=4):
    """
    Saves a comparison grid of hazy (original) vs. clean (enhanced) images.
    
    Args:
        hazy_imgs (Tensor): Original hazy images tensor, shape (B, 3, H, W).
        clean_imgs (Tensor): Enhanced images tensor, shape (B, 3, H, W).
        labels (Tensor or list): Ground truth label indices.
        preds (Tensor or list): Predicted label indices.
        class_names (list): List of class name strings.
        epoch (int): Current epoch number.
        phase (str): 'train' or 'val' (validation) phase identifier.
        output_dir (str): Folder where comparison plot will be saved.
        num_images (int): Number of images to include in the grid.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    num_images = min(num_images, len(hazy_imgs))
    
    # Setup subplots: rows = num_images, cols = 2 (Hazy, Enhanced)
    fig, axes = plt.subplots(num_images, 2, figsize=(8, 2.5 * num_images))
    
    # Handle single image plotting case (so indexing still works)
    if num_images == 1:
        axes = np.expand_dims(axes, axis=0)
        
    for i in range(num_images):
        # Convert tensors back to [H, W, C] numpy arrays
        hazy_np = hazy_imgs[i].detach().cpu().permute(1, 2, 0).numpy()
        clean_np = clean_imgs[i].detach().cpu().permute(1, 2, 0).numpy()
        
        lbl_str = class_names[labels[i]]
        pred_str = class_names[preds[i]]
        
        # Plot hazy image
        axes[i, 0].imshow(hazy_np)
        axes[i, 0].set_title(f"Original (Hazy) | GT: {lbl_str}", fontsize=9)
        axes[i, 0].axis("off")
        
        # Plot clean image (which is identical to input since enhancement is disabled)
        axes[i, 1].imshow(clean_np)
        color = "green" if labels[i] == preds[i] else "red"
        axes[i, 1].set_title(f"Prediction: {pred_str}", color=color, fontsize=9)
        axes[i, 1].axis("off")
        
    plt.tight_layout()
    save_path = os.path.join(output_dir, f"epoch_{epoch}_{phase}.png")
    plt.savefig(save_path, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"Saved visualization comparison to {save_path}")
