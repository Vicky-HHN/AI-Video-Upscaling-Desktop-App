from helix_ultimate.models.sr3_model import SR3Model
import numpy as np

def test_sr3():
    model = SR3Model(scale=4)
    model.load_model()
    dummy_input = np.random.randint(0, 256, (16, 16, 3), dtype=np.uint8)
    output = model.upscale(dummy_input)
    assert output.shape == (64, 64, 3)
    print("SR3 upscale successful.")

if __name__ == "__main__":
    test_sr3()
