import torch
import torch.nn as nn
from .base_model import BaseModel
import numpy as np
import cv2
import os

# Simplified EDSR architecture
class EDSRNet(nn.Module):
    def __init__(self, num_channels=3, num_res_blocks=16, num_features=64, scale_factor=4):
        super(EDSRNet, self).__init__()
        self.head = nn.Conv2d(num_channels, num_features, kernel_size=3, padding=1)

        res_blocks = []
        for _ in range(num_res_blocks):
            res_blocks.append(ResidualBlock(num_features))
        self.body = nn.Sequential(*res_blocks)

        self.tail = nn.Sequential(
            nn.Conv2d(num_features, num_features * (scale_factor ** 2), kernel_size=3, padding=1),
            nn.PixelShuffle(scale_factor),
            nn.Conv2d(num_features, num_channels, kernel_size=3, padding=1)
        )

    def forward(self, x):
        x = self.head(x)
        res = self.body(x)
        res += x
        x = self.tail(res)
        return x

class ResidualBlock(nn.Module):
    def __init__(self, num_features):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(num_features, num_features, kernel_size=3, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(num_features, num_features, kernel_size=3, padding=1)

    def forward(self, x):
        res = self.conv1(x)
        res = self.relu(res)
        res = self.conv2(res)
        res *= 0.1 # Res-scaling
        res += x
        return res

class EDSRModel(BaseModel):
    def __init__(self, scale=4, device=None):
        super().__init__("EDSR", scale, device)

    def load_model(self):
        self.model = EDSRNet(scale_factor=self.scale).to(self.device)
        try:
            # Attempt to download/load actual weights
            weights_path = self.download_weights("eugenesiow/edsr-base", "pytorch_model.bin")
            state_dict = torch.load(weights_path, map_location=self.device)
            # Filter state_dict to match our simplified architecture if necessary
            # or use standard super-image loading if available.
            # For now, we attempt to load and catch errors to stay robust.
            self.model.load_state_dict(state_dict, strict=False)
        except Exception as e:
            print(f"Warning: Could not load EDSR weights ({e}), using initialized weights.")
        self.model.eval()

    def upscale(self, lr_image):
        img = cv2.cvtColor(lr_image, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0
        img = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).to(self.device)

        with torch.no_grad():
            sr_img = self.model(img)

        sr_img = sr_img.squeeze().permute(1, 2, 0).cpu().numpy()
        sr_img = (sr_img * 255.0).clip(0, 255).astype(np.uint8)
        sr_img = cv2.cvtColor(sr_img, cv2.COLOR_RGB2BGR)
        return sr_img
