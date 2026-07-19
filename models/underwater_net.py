import torch
import torch.nn as nn
import torchvision.models as models

class UnderwaterClassifier(nn.Module):
    """
    Standard species classification model using MobileNetV3-Large (with Squeeze-and-Excitation attention).
    Returns: (original_image, logits) to maintain training loop compatibility.
    """
    def __init__(self, num_classes=20, pretrained=True, channels=16):
        super().__init__()
        # Initialize MobileNetV3-Large
        if pretrained:
            weights = models.MobileNet_V3_Large_Weights.DEFAULT
        else:
            weights = None
        self.backbone = models.mobilenet_v3_large(weights=weights)
        
        # Modify the fully connected classifier layer to output target class count
        in_features = self.backbone.classifier[3].in_features
        self.backbone.classifier[3] = nn.Linear(in_features, num_classes)
        
        # Register ImageNet normalization constants as buffers
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        
        # Placeholder for compatibility with train.py TV loss calculation
        self.latest_t = None

    def forward(self, x):
        # 1. Image normalization (directly on input, no enhancement frontend)
        normalized_image = (x - self.mean) / self.std
        
        # 2. Forward pass through classification backbone
        logits = self.backbone(normalized_image)
        
        # Return input image as clean_image to keep interface compatible
        return x, logits
