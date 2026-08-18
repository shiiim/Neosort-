"""
NeoSort - Feature Extractor

Frozen, ImageNet-pretrained MobileNetV2 used purely as a fixed feature
extractor (no fine-tuning). Carried over unchanged from the POC validated
at Review-I - this is the one piece of the original scripts that does not
change in the full pipeline.
"""

import cv2
import numpy as np
import torch
import torchvision.models as models
import torchvision.transforms as T

_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class MobileNetV2FeatureExtractor:
    def __init__(self):
        # Load ImageNet-pretrained MobileNetV2
        weights = models.MobileNet_V2_Weights.IMAGENET1K_V2
        backbone = models.mobilenet_v2(weights=weights)

        # Drop the classifier head -> keep the conv feature extractor
        self.features = backbone.features.to(_DEVICE)
        self.features.eval()

        # Freeze all weights - this is a fixed feature extractor, not fine-tuned
        for p in self.features.parameters():
            p.requires_grad = False

        self.pool = torch.nn.AdaptiveAvgPool2d((1, 1))

        # Standard ImageNet preprocessing
        self.preprocess = T.Compose([
            T.ToPILImage(),
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225]),
        ])

    @torch.no_grad()
    def extract(self, bgr_image: np.ndarray) -> np.ndarray:
        """
        Takes an OpenCV BGR image (as read by cv2.imread / cv2.imdecode),
        returns a 1280-dim embedding vector (numpy array).
        """
        rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        tensor = self.preprocess(rgb).unsqueeze(0).to(_DEVICE)  # 1x3x224x224
        feat_map = self.features(tensor)          # 1x1280x7x7
        pooled = self.pool(feat_map)               # 1x1280x1x1
        embedding = pooled.flatten().cpu().numpy()  # (1280,)
        return embedding
