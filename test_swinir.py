from helix_ultimate.models.swinir_model import SwinIRModel
import numpy as np

def test_swinir():
    model = SwinIRModel(scale=2)
    model.load_model()
    dummy_input = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)
    output = model.upscale(dummy_input)
    assert output.shape == (128, 128, 3)
    print("SwinIR upscale successful.")

if __name__ == "__main__":
    test_swinir()
