import torch
import torch.nn as nn
from .base_model import BaseModel
import numpy as np
import cv2

class Waifu2xNet(nn.Module):
    def __init__(self, scale=2):
        super(Waifu2xNet, self).__init__()
        self.scale = scale
        self.layers = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(128, 3 * (scale**2), 3, padding=1),
            nn.PixelShuffle(scale)
        )

    def forward(self, x):
        return self.layers(x)

class Waifu2xModel(BaseModel):
    def __init__(self, scale=2, device=None):
        super().__init__("Waifu2x", scale, device)

    def load_model(self):
        self.model = Waifu2xNet(scale=self.scale).to(self.device)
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
