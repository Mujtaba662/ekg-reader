"""EfficientNet-B0 (pretrained on ImageNet) with a 6-way multi-label head."""
import torch.nn as nn
from torchvision import models

from common import CLASSES


def make_model(pretrained=True):
    weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
    m = models.efficientnet_b0(weights=weights)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, len(CLASSES))
    return m
