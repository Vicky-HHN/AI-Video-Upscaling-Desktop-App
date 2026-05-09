from PyQt6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, QFileDialog, QScrollArea, QGridLayout
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from .components import ModelSelectCard, ProcessingProgressBar
from ..pipeline.video_processor import VideoProcessor
from ..pipeline.frame_upscaler import FrameUpscaler
from ..pipeline.metrics import MetricsCalculator
from ..models.edsr_model import EDSRModel
from ..models.swinir_model import SwinIRModel
from ..models.esrgan_model import ESRGANModel
from ..models.waifu2x_model import Waifu2xModel
from ..models.sr3_model import SR3Model
import os
import cv2
import time

class UpscaleWorker(QThread):
    progress = pyqtSignal(int, str, str) # value, text, stats
    finished = pyqtSignal(str) # output_path

    def __init__(self, video_path, model_name, scale, output_dir):
        super().__init__()
        self.video_path = video_path
        self.model_name = model_name
        self.scale = scale
        self.output_dir = output_dir
        self.is_running = True

    def run(self):
        vp = VideoProcessor()
        info = vp.get_video_info(self.video_path)

        temp_dir = os.path.join(self.output_dir, "temp_frames")
        os.makedirs(temp_dir, exist_ok=True)

        self.progress.emit(10, "Loading model...", "")
        model_class = {
            "EDSR": EDSRModel, "SwinIR": SwinIRModel, "ESRGAN": ESRGANModel,
            "Waifu2x": Waifu2xModel, "SR3": SR3Model
        }[self.model_name]

        model = model_class(scale=self.scale)
        model.load_model()
        upscaler = FrameUpscaler(model)

        self.progress.emit(20, "Extracting frames...", "")
        cap = cv2.VideoCapture(self.video_path)
        total_frames = info['frame_count']

        sr_frames_dir = os.path.join(self.output_dir, "sr_frames")
        os.makedirs(sr_frames_dir, exist_ok=True)

        count = 0
        total_psnr = 0
        while self.is_running:
            ret, frame = cap.read()
            if not ret: break

            sr_frame = upscaler.upscale_frame(frame)
            cv2.imwrite(os.path.join(sr_frames_dir, f"frame_{count:06d}.png"), sr_frame)

            # Simple metrics calculation for progress
            psnr = MetricsCalculator.calculate_psnr(frame, sr_frame)
            total_psnr += psnr

            count += 1
            progress_val = 20 + int((count / total_frames) * 70)
            stats = f"Frame {count}/{total_frames} | PSNR: {psnr:.2f}dB"
            self.progress.emit(progress_val, f"Upscaling frame {count}...", stats)

        cap.release()

        if self.is_running:
            self.progress.emit(95, "Combining frames...", "")
            output_path = os.path.join(self.output_dir, f"upscaled_{os.path.basename(self.video_path)}")
            vp.combine_frames(sr_frames_dir, self.video_path, output_path, info['fps'])
            self.finished.emit(output_path)

        model.unload()

    def stop(self):
        self.is_running = False

class UpscaleScreen(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.layout = QVBoxLayout(self)
        self.selected_video = None
        self.selected_model = None
        self.selected_scale = 4
        self.init_step1()

    def clear_layout(self):
        while self.layout.count():
            child = self.layout.takeAt(0)
            if child.widget():
                child.widget().deleteLater()
            elif child.layout():
                # Should recursively clear layouts if needed, but keeping it simple
                pass

    def init_step1(self):
        self.clear_layout()
        self.layout.addWidget(QLabel("Step 1: Select Video"))
        btn_browse = QPushButton("Browse Video")
        btn_browse.clicked.connect(self.browse_video)
        self.layout.addWidget(btn_browse)
        self.info_label = QLabel("")
        self.layout.addWidget(self.info_label)
        self.layout.addStretch()

    def browse_video(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Open Video", "", "Video Files (*.mp4 *.mkv *.avi *.mov *.webm)")
        if file_path:
            self.selected_video = file_path
            vp = VideoProcessor()
            info = vp.get_video_info(file_path)
            self.info_label.setText(f"File: {os.path.basename(file_path)}\n"
                                     f"Res: {info['width']}x{info['height']}\n"
                                     f"FPS: {info['fps']}\n"
                                     f"Frames: {info['frame_count']}")
            btn_next = QPushButton("Next: Choose Model")
            btn_next.clicked.connect(self.init_step2)
            self.layout.addWidget(btn_next)

    def init_step2(self):
        self.clear_layout()
        self.layout.addWidget(QLabel("Step 2: Choose Model"))
        scroll = QScrollArea()
        grid_widget = QWidget()
        grid = QGridLayout(grid_widget)
        models = [
            ("EDSR", "Enhanced Deep SR", "Moderate", "Excellent", "Best for scientific/medical precision", "4-5GB"),
            ("SwinIR", "Swin Transformer", "Slow", "Outstanding", "Best for complex degradations", "5-10GB"),
            ("ESRGAN", "Enhanced SRGAN", "Moderate", "Excellent", "Best for photorealistic textures", "4-5GB"),
            ("Waifu2x", "Lightweight CNN", "Fast", "Good", "Best for anime and 2D art", "2-3GB"),
            ("SR3", "Diffusion Model", "Very Slow", "Outstanding", "Best for maximum perceptual quality", "8-12GB"),
        ]
        for i, m in enumerate(models):
            card = ModelSelectCard(*m)
            card.clicked.connect(self.model_selected)
            grid.addWidget(card, i // 2, i % 2)
        scroll.setWidget(grid_widget)
        scroll.setWidgetResizable(True)
        self.layout.addWidget(scroll)

    def model_selected(self, model_name):
        self.selected_model = model_name
        self.init_step3()

    def init_step3(self):
        self.clear_layout()
        self.layout.addWidget(QLabel(f"Step 3: Set Scale Factor for {self.selected_model}"))
        scales_layout = QHBoxLayout()
        for s in [2, 4]:
            btn = QPushButton(f"{s}x")
            btn.clicked.connect(lambda checked, sc=s: self.scale_selected(sc))
            scales_layout.addWidget(btn)
        self.layout.addLayout(scales_layout)

    def scale_selected(self, scale):
        self.selected_scale = scale
        self.init_step4()

    def init_step4(self):
        self.clear_layout()
        self.layout.addWidget(QLabel("Step 4: Processing"))
        self.pbar = ProcessingProgressBar()
        self.layout.addWidget(self.pbar)
        self.btn_cancel = QPushButton("Cancel")
        self.layout.addWidget(self.btn_cancel)

        self.worker = UpscaleWorker(self.selected_video, self.selected_model, self.selected_scale, "results")
        self.worker.progress.connect(self.pbar.set_progress)
        self.worker.progress.connect(lambda v, t, s: self.pbar.set_stats(s))
        self.worker.finished.connect(self.init_step5)
        self.btn_cancel.clicked.connect(self.worker.stop)
        self.worker.start()

    def init_step5(self, output_path):
        self.clear_layout()
        self.layout.addWidget(QLabel("Step 5: Completion Summary"))
        self.layout.addWidget(QLabel(f"Video upscaled successfully!\nOutput: {output_path}"))
        btn_done = QPushButton("Back to Dashboard")
        btn_done.clicked.connect(self.init_step1)
        self.layout.addWidget(btn_done)
