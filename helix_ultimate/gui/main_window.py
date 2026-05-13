from PyQt6.QtWidgets import QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, QStackedWidget
from PyQt6.QtCore import Qt
from .components import HardwareInfoPanel
from ..pipeline.hardware_detector import HardwareDetector

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Helix Ultimate - AI Video Upscaling")
        self.setMinimumSize(1200, 800)
        self.setStyleSheet("background-color: #1A1A1A; color: #F5F0E8;")

        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        self.main_layout = QHBoxLayout(self.central_widget)

        # Sidebar
        self.sidebar = QWidget()
        self.sidebar.setFixedWidth(250)
        self.sidebar.setStyleSheet("background-color: #1B4F4F; border-right: 2px solid #A0174F;")
        sidebar_layout = QVBoxLayout(self.sidebar)

        title = QLabel("HELIX ULTIMATE")
        title.setStyleSheet("font-size: 20px; font-weight: bold; color: #E8B84B; margin-bottom: 20px;")
        sidebar_layout.addWidget(title)

        self.btn_dashboard = QPushButton("Dashboard")
        self.btn_upscale = QPushButton("Upscale Video")
        self.btn_benchmark = QPushButton("Run Benchmark")
        self.btn_results = QPushButton("View Past Results")
        self.btn_settings = QPushButton("Settings")

        for btn in [self.btn_dashboard, self.btn_upscale, self.btn_benchmark, self.btn_results, self.btn_settings]:
            btn.setStyleSheet("""
                QPushButton { background-color: transparent; border: none; text-align: left; padding: 10px; font-size: 14px; }
                QPushButton:hover { background-color: #A0174F; }
            """)
            sidebar_layout.addWidget(btn)

        sidebar_layout.addStretch()

        self.hardware_panel = HardwareInfoPanel()
        sidebar_layout.addWidget(self.hardware_panel)

        self.main_layout.addWidget(self.sidebar)

        # Stacked Widget for screens
        self.screens = QStackedWidget()
        self.main_layout.addWidget(self.screens)

        # Dashboard Screen
        self.dashboard_screen = QWidget()
        dash_layout = QVBoxLayout(self.dashboard_screen)
        dash_layout.addWidget(QLabel("Welcome to Helix Ultimate"))
        # Quick-start buttons
        quick_start_layout = QHBoxLayout()
        btn_quick_upscale = QPushButton("Upscale Video")
        btn_quick_benchmark = QPushButton("Run Benchmark")
        for btn in [btn_quick_upscale, btn_quick_benchmark]:
            btn.setFixedSize(200, 100)
            btn.setStyleSheet("background-color: #A0174F; border-radius: 10px; font-weight: bold;")
            quick_start_layout.addWidget(btn)
        dash_layout.addLayout(quick_start_layout)
        dash_layout.addStretch()

        self.screens.addWidget(self.dashboard_screen)

        # Connect sidebar buttons
        self.btn_dashboard.clicked.connect(lambda: self.screens.setCurrentIndex(0))
        # More connections will be added as screens are implemented

        self.update_hardware()

    def update_hardware(self):
        summary = HardwareDetector.get_system_summary()
        self.hardware_panel.update_info(summary)
