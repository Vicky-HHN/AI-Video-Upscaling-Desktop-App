from PyQt6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, QTableWidget, QTableWidgetItem, QHeaderView
from PyQt6.QtCore import Qt, QThread, pyqtSignal
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from ..benchmark.benchmark_runner import BenchmarkRunner
from ..benchmark.benchmark_store import BenchmarkStore
import numpy as np
import cv2

class BenchmarkWorker(QThread):
    results_ready = pyqtSignal(list)
    status_update = pyqtSignal(str)

    def __init__(self, image):
        super().__init__()
        self.image = image

    def run(self):
        self.status_update.emit("Running benchmarks (this may take a few minutes)...")
        runner = BenchmarkRunner()
        # For demo, only run a few to avoid long waits
        results = runner.run_benchmark(self.image, models_to_test=["EDSR", "Waifu2x"], scales=[2])
        self.results_ready.emit(results)

class BenchmarkScreen(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.layout = QVBoxLayout(self)
        self.layout.addWidget(QLabel("Local Benchmarking System"))

        self.btn_start = QPushButton("Run All Benchmarks")
        self.btn_start.setStyleSheet("background-color: #A0174F; font-weight: bold; padding: 10px;")
        self.btn_start.clicked.connect(self.start_benchmark_thread)
        self.layout.addWidget(self.btn_start)

        self.status_label = QLabel("Ready")
        self.layout.addWidget(self.status_label)

        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(["Model", "Scale", "Time (s)", "PSNR", "SSIM", "VRAM (GB)", "Speed (MP/s)"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setStyleSheet("background-color: #1A1A1A; color: #F5F0E8;")
        self.layout.addWidget(self.table)

        self.figure, self.ax = plt.subplots(figsize=(5, 3))
        self.canvas = FigureCanvas(self.figure)
        self.figure.patch.set_facecolor('#1A1A1A')
        self.ax.set_facecolor('#1A1A1A')
        self.ax.tick_params(colors='#F5F0E8')
        self.ax.xaxis.label.set_color('#F5F0E8')
        self.ax.yaxis.label.set_color('#F5F0E8')
        self.layout.addWidget(self.canvas)

    def start_benchmark_thread(self):
        self.btn_start.setEnabled(False)
        dummy_img = np.random.randint(0, 256, (512, 512, 3), dtype=np.uint8)
        self.worker = BenchmarkWorker(dummy_img)
        self.worker.status_update.connect(self.status_label.setText)
        self.worker.results_ready.connect(self.on_benchmark_finished)
        self.worker.start()

    def on_benchmark_finished(self, results):
        self.display_results(results)
        store = BenchmarkStore()
        store.save_results(results)
        self.status_label.setText("Benchmark complete.")
        self.btn_start.setEnabled(True)

    def display_results(self, results):
        self.table.setRowCount(0)
        models = []
        speeds = []
        for i, res in enumerate(results):
            self.table.insertRow(i)
            self.table.setItem(i, 0, QTableWidgetItem(res['model']))
            self.table.setItem(i, 1, QTableWidgetItem(str(res['scale'])))
            self.table.setItem(i, 2, QTableWidgetItem(f"{res['time']:.3f}"))
            self.table.setItem(i, 3, QTableWidgetItem(f"{res['psnr']:.2f}"))
            self.table.setItem(i, 4, QTableWidgetItem(f"{res['ssim']:.4f}"))
            self.table.setItem(i, 5, QTableWidgetItem(f"{res['vram_peak']:.2f}"))
            self.table.setItem(i, 6, QTableWidgetItem(f"{res['speed_mps']:.2f}"))
            models.append(f"{res['model']} {res['scale']}x")
            speeds.append(res['speed_mps'])
        self.ax.clear()
        self.ax.bar(models, speeds, color='#A0174F')
        self.ax.set_ylabel("Speed (MP/s)")
        self.ax.set_title("Inference Speed Comparison", color='#E8B84B')
        self.canvas.draw()
