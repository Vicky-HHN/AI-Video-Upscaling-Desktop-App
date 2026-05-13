import sys
import os

# Add the project root to sys.path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from PyQt6.QtWidgets import QApplication
from helix_ultimate.gui.main_window import MainWindow
from helix_ultimate.gui.upscale_screen import UpscaleScreen
from helix_ultimate.gui.benchmark_screen import BenchmarkScreen
from helix_ultimate.gui.settings_screen import SettingsScreen
from helix_ultimate.gui.comparison_viewer import ComparisonViewer

def main():
    app = QApplication(sys.argv)

    window = MainWindow()

    # Instantiate screens and add to stacked widget
    upscale_screen = UpscaleScreen()
    benchmark_screen = BenchmarkScreen()
    settings_screen = SettingsScreen()
    comparison_viewer = ComparisonViewer()

    window.screens.addWidget(upscale_screen)       # Index 1
    window.screens.addWidget(benchmark_screen)     # Index 2
    window.screens.addWidget(comparison_viewer)    # Index 3
    window.screens.addWidget(settings_screen)      # Index 4

    # Connect sidebar buttons to switch screens
    window.btn_upscale.clicked.connect(lambda: window.screens.setCurrentIndex(1))
    window.btn_benchmark.clicked.connect(lambda: window.screens.setCurrentIndex(2))
    window.btn_results.clicked.connect(lambda: window.screens.setCurrentIndex(3)) # Reusing comparison for results view
    window.btn_settings.clicked.connect(lambda: window.screens.setCurrentIndex(4))

    window.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
