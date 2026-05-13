import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr_metric
from skimage.metrics import structural_similarity as ssim_metric
import cv2

class MetricsCalculator:
    @staticmethod
    def calculate_psnr(img1, img2):
        """
        img1, img2: numpy arrays in HWC BGR/RGB format
        """
        # Ensure images are the same size
        if img1.shape != img2.shape:
            img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))

        return psnr_metric(img1, img2, data_range=255)

    @staticmethod
    def calculate_ssim(img1, img2):
        """
        img1, img2: numpy arrays in HWC BGR/RGB format
        """
        # Ensure images are the same size
        if img1.shape != img2.shape:
            img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))

        # SSIM usually performs better on grayscale or with win_size
        # For multi-channel, we specify channel_axis
        return ssim_metric(img1, img2, channel_axis=2, data_range=255)

    @staticmethod
    def get_quality_label(psnr, ssim):
        if psnr >= 35 and ssim >= 0.90:
            return "Excellent"
        elif psnr >= 30 and ssim >= 0.80:
            return "Very Good"
        elif psnr >= 25 and ssim >= 0.70:
            return "Good"
        else:
            return "Poor"
