import sys
import os
import unittest
import numpy as np

# Mocking PyQt6 for tests that don't need GUI display
from unittest.mock import MagicMock
sys.modules['PyQt6.QtWidgets'] = MagicMock()
sys.modules['PyQt6.QtCore'] = MagicMock()
sys.modules['PyQt6.QtGui'] = MagicMock()
sys.modules['matplotlib.backends.backend_qt5agg'] = MagicMock()

from helix_ultimate.pipeline.metrics import MetricsCalculator
from helix_ultimate.pipeline.hardware_detector import HardwareDetector
from helix_ultimate.models.edsr_model import EDSRModel

class TestHelixUltimate(unittest.TestCase):
    def test_metrics(self):
        img1 = np.zeros((100, 100, 3), dtype=np.uint8)
        img2 = np.zeros((100, 100, 3), dtype=np.uint8)
        psnr = MetricsCalculator.calculate_psnr(img1, img2)
        self.assertEqual(psnr, float('inf'))

    def test_hardware(self):
        summary = HardwareDetector.get_system_summary()
        self.assertIn('cpu', summary)
        self.assertIn('ram', summary)

    def test_model_instantiation(self):
        model = EDSRModel(scale=2)
        model.load_model()
        self.assertIsNotNone(model.model)

if __name__ == "__main__":
    unittest.main()
