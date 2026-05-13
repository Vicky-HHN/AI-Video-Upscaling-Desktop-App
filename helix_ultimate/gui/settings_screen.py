import os
from PyQt6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QLabel, QComboBox, QLineEdit, QPushButton, QCheckBox
from PyQt6.QtCore import Qt

class SettingsScreen(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.layout = QVBoxLayout(self)
        self.layout.addWidget(QLabel("<h1>Settings</h1>"))

        # Device Selection
        device_layout = QHBoxLayout()
        device_layout.addWidget(QLabel("Inference Device:"))
        self.combo_device = QComboBox()
        self.combo_device.addItems(["Auto", "CPU", "GPU 0 (NVIDIA RTX)"])
        device_layout.addWidget(self.combo_device)
        self.layout.addLayout(device_layout)

        # Directories
        self.layout.addWidget(QLabel("Default Output Directory:"))
        self.edit_output = QLineEdit(os.path.join(os.getcwd(), "results"))
        self.layout.addWidget(self.edit_output)

        # Toggles
        self.check_temporal = QCheckBox("Enable Temporal Consistency")
        self.layout.addWidget(self.check_temporal)

        self.check_tiling = QCheckBox("Auto-Tiling for Large Images")
        self.check_tiling.setChecked(True)
        self.layout.addWidget(self.check_tiling)

        # FFmpeg
        self.layout.addWidget(QLabel("FFmpeg Path:"))
        self.edit_ffmpeg = QLineEdit("ffmpeg")
        self.layout.addWidget(self.edit_ffmpeg)

        self.btn_save = QPushButton("Save Settings")
        self.btn_save.setStyleSheet("background-color: #1B4F4F; color: white; padding: 10px;")
        self.layout.addWidget(self.btn_save)

        self.layout.addStretch()
