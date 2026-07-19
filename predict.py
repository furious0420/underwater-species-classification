import datasets
import os
import sys
import random
import torch
import torchvision.transforms as transforms
from datasets import load_dataset
from PIL import Image

# Ensure root directory is in python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.underwater_net import UnderwaterClassifier

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 1. Load validation dataset
    print("Loading Hugging Face AQUA20 validation dataset...")
    ds = load_dataset("taufiktrf/AQUA20", split="test")
    classes = ds.features["label"].names
    
    # 2. Load the trained model checkpoint
    model = UnderwaterClassifier(num_classes=len(classes), pretrained=False).to(device)
    checkpoint_path = "runs/best_model.pth"
    
    if os.path.exists(checkpoint_path):
        print(f"Loading weights from {checkpoint_path}...")
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        print(f"ERROR: Checkpoint not found at {checkpoint_path}!")
        sys.exit(1)
        
    model.eval()
    
    # 3. Preprocess transform
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])
    
    # Re-seed the generator to ensure randomness
    random.seed()
    
    # Run prediction for 3 random validation images
    print("\n================ Running 3 Random Predictions ================")
    for i in range(3):
        idx = random.randint(0, len(ds) - 1)
        sample = ds[idx]
        image = sample["image"].convert("RGB")
        true_label_idx = sample["label"]
        true_label_name = classes[true_label_idx]
        
        input_tensor = transform(image).unsqueeze(0).to(device)
        
        with torch.no_grad():
            _, logits = model(input_tensor)
            probabilities = torch.softmax(logits, dim=1)[0]
            top_confidences, top_indices = torch.topk(probabilities, min(3, len(classes)))
            
        print(f"\n--- Random Sample {i+1} (Index: {idx}) ---")
        print(f"True Species:      {true_label_name}")
        print("Top 3 Predictions:")
        for rank in range(min(3, len(classes))):
            pred_name = classes[top_indices[rank].item()]
            conf = top_confidences[rank].item() * 100
            print(f"  {rank+1}. {pred_name:<15} ({conf:.2f}%)")
    print("\n============================================================")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback
        with open("predict_error.txt", "w") as f:
            f.write(traceback.format_exc())
        raise e
