from PyQt6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QLabel, QProgressBar, QFrame
from PyQt6.QtCore import Qt, pyqtSignal

class HardwareInfoPanel(QFrame):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFrameStyle(QFrame.Shape.StyledPanel | QFrame.Shadow.Raised)
        self.setStyleSheet("background-color: #1A1A1A; color: #F5F0E8; border: 1px solid #1B4F4F; border-radius: 5px;")

        layout = QVBoxLayout(self)
        self.title = QLabel("Hardware Information")
        self.title.setStyleSheet("font-weight: bold; color: #E8B84B;")
        layout.addWidget(self.title)

        self.gpu_label = QLabel("GPU: Detecting...")
        self.vram_label = QLabel("VRAM: -")
        self.cpu_label = QLabel("CPU: -")
        self.ram_label = QLabel("RAM: -")

        layout.addWidget(self.gpu_label)
        layout.addWidget(self.vram_label)
        layout.addWidget(self.cpu_label)
        layout.addWidget(self.ram_label)

    def update_info(self, summary):
        if summary['gpus']:
            gpu = summary['gpus'][0]
            self.gpu_label.setText(f"GPU: {gpu['name']}")
            self.vram_label.setText(f"VRAM: {gpu['available_vram']:.2f} GB / {gpu['total_vram']:.2f} GB")
        else:
            self.gpu_label.setText("GPU: None detected (using CPU)")
            self.vram_label.setText("VRAM: N/A")

        self.cpu_label.setText(f"CPU: {summary['cpu']['cores']} Cores ({summary['cpu']['usage_percent']}%)")
        self.ram_label.setText(f"RAM: {summary['ram']['available']:.2f} GB / {summary['ram']['total']:.2f} GB")

class ModelSelectCard(QFrame):
    clicked = pyqtSignal(str)

    def __init__(self, name, full_name, speed, quality, description, vram, parent=None):
        super().__init__(parent)
        self.name = name
        self.setFrameStyle(QFrame.Shape.StyledPanel | QFrame.Shadow.Raised)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setStyleSheet("""
            ModelSelectCard { background-color: #1B4F4F; color: #F5F0E8; border-radius: 10px; padding: 10px; }
            ModelSelectCard:hover { background-color: #A0174F; }
        """)

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(f"<b>{name}</b> ({full_name})"))
        layout.addWidget(QLabel(f"Speed: {speed}"))
        layout.addWidget(QLabel(f"Quality: {quality}"))
        layout.addWidget(QLabel(description))
        layout.addWidget(QLabel(f"Est. VRAM: {vram}"))

    def mousePressEvent(self, event):
        self.clicked.emit(self.name)

class ProcessingProgressBar(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)

        self.label = QLabel("Processing...")
        self.label.setStyleSheet("color: #F5F0E8;")
        layout.addWidget(self.label)

        self.pbar = QProgressBar()
        self.pbar.setStyleSheet("""
            QProgressBar { border: 1px solid #1B4F4F; border-radius: 5px; text-align: center; color: white; background-color: #1A1A1A; }
            QProgressBar::chunk { background-color: #A0174F; }
        """)
        layout.addWidget(self.pbar)

        self.stats_label = QLabel("")
        self.stats_label.setStyleSheet("color: #E8B84B; font-size: 10px;")
        layout.addWidget(self.stats_label)

    def set_progress(self, value, text=None):
        self.pbar.setValue(value)
        if text:
            self.label.setText(text)

    def set_stats(self, stats_text):
        self.stats_label.setText(stats_text)
