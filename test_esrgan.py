from helix_ultimate.models.esrgan_model import ESRGANModel
import numpy as np

def test_esrgan():
    model = ESRGANModel(scale=4)
    model.load_model()
    dummy_input = np.random.randint(0, 256, (32, 32, 3), dtype=np.uint8)
    output = model.upscale(dummy_input)
    assert output.shape == (128, 128, 3)
    print("ESRGAN upscale successful.")

if __name__ == "__main__":
    test_esrgan()
