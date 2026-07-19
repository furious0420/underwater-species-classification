import torch
from torch.utils.data import DataLoader
from datasets import load_dataset
from torchvision import transforms

def get_transforms(is_train=True):
    """
    Returns image transformation pipeline.
    Note that normalization is handled inside the model wrapper to keep
    the enhancement output in [0, 1] range for visual verification.
    """
    if is_train:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            transforms.ToTensor(),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
        ])

def get_dataloaders(batch_size=32, num_workers=0):
    """
    Loads Hugging Face 'taufiktrf/AQUA20' dataset, applies torchvision transforms,
    and returns train and validation dataloaders along with class names.
    """
    print("Loading Hugging Face 'taufiktrf/AQUA20' dataset...")
    dataset = load_dataset("taufiktrf/AQUA20")
    
    train_transform = get_transforms(is_train=True)
    val_transform = get_transforms(is_train=False)
    
    def transform_train(examples):
        # Convert to RGB to ensure 3 channels
        images = [train_transform(img.convert("RGB")) for img in examples["image"]]
        labels = examples["label"]
        return {"image": images, "label": labels}
        
    def transform_val(examples):
        images = [val_transform(img.convert("RGB")) for img in examples["image"]]
        labels = examples["label"]
        return {"image": images, "label": labels}
        
    # Set transform on HF datasets
    train_dataset = dataset["train"].with_transform(transform_train)
    val_dataset = dataset["test"].with_transform(transform_val)
    
    def collate_fn(batch):
        images = torch.stack([x["image"] for x in batch])
        labels = torch.tensor([x["label"] for x in batch], dtype=torch.long)
        return images, labels

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn
    )
    
    class_names = dataset["train"].features["label"].names
    
    return train_loader, val_loader, class_names
