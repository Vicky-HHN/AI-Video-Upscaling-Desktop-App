from helix_ultimate.models.edsr_model import EDSRModel
import numpy as np

def test_edsr():
    model = EDSRModel(scale=4)
    model.load_model()
    print("EDSR Model loaded.")

    dummy_input = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)
    output = model.upscale(dummy_input)
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    assert output.shape == (256, 256, 3)
    print("EDSR upscale successful.")

if __name__ == "__main__":
    test_edsr()
