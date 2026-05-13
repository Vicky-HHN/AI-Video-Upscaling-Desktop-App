import time
import torch
import psutil
import numpy as np
from helix_ultimate.pipeline.metrics import MetricsCalculator
from helix_ultimate.models.edsr_model import EDSRModel
from helix_ultimate.models.swinir_model import SwinIRModel
from helix_ultimate.models.esrgan_model import ESRGANModel
from helix_ultimate.models.waifu2x_model import Waifu2xModel
from helix_ultimate.models.sr3_model import SR3Model

class BenchmarkRunner:
    def __init__(self, device=None):
        self.device = device if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def run_benchmark(self, test_image, models_to_test=None, scales=[2, 4]):
        if models_to_test is None:
            models_to_test = ["EDSR", "SwinIR", "ESRGAN", "Waifu2x", "SR3"]

        results = []
        for model_name in models_to_test:
            for scale in scales:
                # Some models only support specific scales
                if model_name == "ESRGAN" and scale != 4: continue
                if model_name == "Waifu2x" and scale not in [2, 4]: continue
                if model_name == "SR3" and scale != 4: continue

                print(f"Benchmarking {model_name} at {scale}x...")
                res = self.benchmark_model(model_name, scale, test_image)
                results.append(res)

        return results

    def benchmark_model(self, model_name, scale, test_image):
        # Instantiate model
        model_class = {
            "EDSR": EDSRModel,
            "SwinIR": SwinIRModel,
            "ESRGAN": ESRGANModel,
            "Waifu2x": Waifu2xModel,
            "SR3": SR3Model
        }[model_name]

        model = model_class(scale=scale, device=self.device)
        model.load_model()

        # Reference for metrics (mocking a high-res image by downscaling test_image first)
        h, w, _ = test_image.shape
        lr_h, lr_w = h // scale, w // scale
        lr_image = cv2.resize(test_image, (lr_w, lr_h), interpolation=cv2.INTER_CUBIC)
        ref_image = cv2.resize(lr_image, (w, h), interpolation=cv2.INTER_CUBIC) # This is just a baseline

        # Measure performance
        start_time = time.time()

        # Peak VRAM/RAM monitoring (simple version)
        process = psutil.Process()
        start_ram = process.memory_info().rss / (1024**3)
        start_vram = torch.cuda.memory_allocated(self.device) / (1024**3) if self.device.type == 'cuda' else 0

        # Inference
        sr_image = model.upscale(lr_image)

        end_time = time.time()
        peak_ram = process.memory_info().rss / (1024**3)
        peak_vram = torch.cuda.max_memory_allocated(self.device) / (1024**3) if self.device.type == 'cuda' else 0

        duration = end_time - start_time
        psnr = MetricsCalculator.calculate_psnr(test_image, sr_image)
        ssim = MetricsCalculator.calculate_ssim(test_image, sr_image)

        mp = (h * w) / 1_000_000
        mps = mp / duration if duration > 0 else 0

        model.unload()

        return {
            'model': model_name,
            'scale': scale,
            'time': duration,
            'psnr': psnr,
            'ssim': ssim,
            'vram_peak': peak_vram,
            'ram_peak': peak_ram,
            'speed_mps': mps,
            'fps_est': 1 / duration if duration > 0 else 0,
            'timestamp': time.strftime("%Y-%m-%d %H:%M:%S")
        }

import cv2
