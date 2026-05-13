from helix_ultimate.pipeline.hardware_detector import HardwareDetector
import json

def test_hardware_detection():
    summary = HardwareDetector.get_system_summary()
    print(json.dumps(summary, indent=4))
    best_device = HardwareDetector.select_best_device()
    print(f"Best device: {best_device}")

if __name__ == "__main__":
    test_hardware_detection()
