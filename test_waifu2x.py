from helix_ultimate.models.waifu2x_model import Waifu2xModel
import numpy as np

def test_waifu2x():
    model = Waifu2xModel(scale=2)
    model.load_model()
    dummy_input = np.random.randint(0, 256, (32, 32, 3), dtype=np.uint8)
    output = model.upscale(dummy_input)
    assert output.shape == (64, 64, 3)
    print("Waifu2x upscale successful.")

if __name__ == "__main__":
    test_waifu2x()
