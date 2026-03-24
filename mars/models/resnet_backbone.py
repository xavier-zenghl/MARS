import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


class ResNetBackbone(nn.Module):
    """ResNet18 backbone that extracts multi-layer features.

    Returns features from 5 stages of ResNet18:
      - layer0 (conv1+bn1+relu+maxpool): (B, 64, H/4, W/4)
      - layer1: (B, 64, H/4, W/4)
      - layer2: (B, 128, H/8, W/8)
      - layer3: (B, 256, H/16, W/16)
      - layer4: (B, 512, H/32, W/32)
    """

    def __init__(self, pretrained=True):
        super().__init__()
        if pretrained:
            backbone = resnet18(weights=ResNet18_Weights.DEFAULT)
        else:
            backbone = resnet18(weights=None)

        self.layer0 = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
        )
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

    def forward(self, x):
        """
        Args:
            x: (B, 3, H, W) RGB image tensor.
        Returns:
            List of 5 feature tensors from each stage.
        """
        f0 = self.layer0(x)
        f1 = self.layer1(f0)
        f2 = self.layer2(f1)
        f3 = self.layer3(f2)
        f4 = self.layer4(f3)
        return [f0, f1, f2, f3, f4]
