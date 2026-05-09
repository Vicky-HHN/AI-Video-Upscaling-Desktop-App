import torch
import numpy as np
import cv2

class FrameUpscaler:
    def __init__(self, model, tile_size=512, tile_pad=32):
        self.model = model
        self.tile_size = tile_size
        self.tile_pad = tile_pad
        self.scale = model.scale

    def upscale_frame(self, frame):
        """Upscale a single frame with tiling support to avoid OOM."""
        try:
            # Try full frame first
            return self.model.upscale(frame)
        except RuntimeError as e:
            if "out of memory" in str(e):
                print("GPU OOM detected, falling back to tiling...")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                return self.upscale_with_tiling(frame)
            else:
                raise e

    def upscale_with_tiling(self, frame):
        h, w, c = frame.shape
        sr_h, sr_w = h * self.scale, w * self.scale
        sr_frame = np.zeros((sr_h, sr_w, c), dtype=np.uint8)

        # Simple tiling logic
        for y in range(0, h, self.tile_size):
            for x in range(0, w, self.tile_size):
                # Extract tile with padding
                y1, x1 = max(0, y - self.tile_pad), max(0, x - self.tile_pad)
                y2, x2 = min(h, y + self.tile_size + self.tile_pad), min(w, x + self.tile_size + self.tile_pad)

                tile = frame[y1:y2, x1:x2]
                sr_tile = self.model.upscale(tile)

                # Calculate coordinates in SR image
                sy1, sx1 = (y - y1) * self.scale, (x - x1) * self.scale
                sy2, sx2 = sy1 + min(self.tile_size, h - y) * self.scale, sx1 + min(self.tile_size, w - x) * self.scale

                # Crop and paste
                sr_frame[y*self.scale : (y + min(self.tile_size, h-y))*self.scale,
                         x*self.scale : (x + min(self.tile_size, w-x))*self.scale] = \
                         sr_tile[sy1:sy2, sx1:sx2]

        return sr_frame

    def set_model(self, model):
        self.model = model
        self.scale = model.scale
