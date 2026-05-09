import cv2
import numpy as np
from helix_ultimate.benchmark.benchmark_runner import BenchmarkRunner

def test_benchmark():
    dummy_img = np.random.randint(0, 256, (256, 256, 3), dtype=np.uint8)
    runner = BenchmarkRunner()
    # Test with just one model to save time
    results = runner.run_benchmark(dummy_img, models_to_test=["Waifu2x"], scales=[2])
    print(results)
    assert len(results) == 1
    assert results[0]['model'] == "Waifu2x"
    print("Benchmark runner test successful.")

if __name__ == "__main__":
    test_benchmark()
