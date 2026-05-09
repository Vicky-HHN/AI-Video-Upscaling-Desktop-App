from PyQt6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QLabel, QSlider, QPushButton, QSplitter
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QImage, QPixmap
import cv2

class ComparisonViewer(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.layout = QVBoxLayout(self)

        # Splitter for side-by-side or overlay
        self.splitter = QSplitter(Qt.Orientation.Horizontal)

        self.left_view = QLabel("Original")
        self.right_view = QLabel("Upscaled")

        for view in [self.left_view, self.right_view]:
            view.setAlignment(Qt.AlignmentFlag.AlignCenter)
            view.setStyleSheet("background-color: #000; border: 1px solid #1B4F4F;")
            self.splitter.addWidget(view)

        self.layout.addWidget(self.splitter)

        # Controls
        controls = QHBoxLayout()
        self.slider = QSlider(Qt.Orientation.Horizontal)
        controls.addWidget(QLabel("Frame:"))
        controls.addWidget(self.slider)

        self.btn_play = QPushButton("Play")
        controls.addWidget(self.btn_play)

        self.layout.addLayout(controls)

        self.metrics_panel = QLabel("PSNR: - dB | SSIM: -")
        self.metrics_panel.setStyleSheet("color: #E8B84B; font-weight: bold;")
        self.layout.addWidget(self.metrics_panel)

    def load_images(self, original, upscaled):
        # original, upscaled are numpy BGR
        self.set_pixmap(self.left_view, original)
        self.set_pixmap(self.right_view, upscaled)

    def set_pixmap(self, label, img):
        h, w, c = img.shape
        bytes_per_line = c * w
        q_img = QImage(img.data, w, h, bytes_per_line, QImage.Format.Format_BGR888)
        pixmap = QPixmap.fromImage(q_img)
        label.setPixmap(pixmap.scaled(label.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
