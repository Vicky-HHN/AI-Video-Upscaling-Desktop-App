import numpy as np
from helix_ultimate.pipeline.metrics import MetricsCalculator

def test_metrics():
    # Create dummy images
    img1 = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
    img2 = img1.copy()

    psnr = MetricsCalculator.calculate_psnr(img1, img2)
    ssim = MetricsCalculator.calculate_ssim(img1, img2)

    print(f"Perfect match - PSNR: {psnr}, SSIM: {ssim}")
    assert psnr == float('inf') or psnr > 100
    assert ssim == 1.0

    # Slight difference
    img3 = img1.copy().astype(np.float32)
    img3[0, 0, 0] += 1
    img3 = np.clip(img3, 0, 255).astype(np.uint8)

    psnr2 = MetricsCalculator.calculate_psnr(img1, img3)
    ssim2 = MetricsCalculator.calculate_ssim(img1, img3)
    print(f"Slight difference - PSNR: {psnr2}, SSIM: {ssim2}")

    label = MetricsCalculator.get_quality_label(psnr2, ssim2)
    print(f"Label: {label}")

if __name__ == "__main__":
    test_metrics()
