# Helix Ultimate - AI Video Upscaling

Helix Ultimate is a Python-based desktop application for local, AI-powered video upscaling. It supports multiple state-of-the-art super-resolution models and provides a comprehensive benchmarking system.

## Features
- **5 AI Models**: EDSR, SwinIR, ESRGAN, Waifu2x, and SR3.
- **Local Processing**: Runs fully offline with CPU and GPU support.
- **Hardware Detection**: Automatically profiles your system (NVIDIA CUDA/AMD ROCm).
- **Benchmarking**: Test all models on your hardware and visualize results.
- **Comparison Viewer**: Side-by-side comparison of original and upscaled footage.
- **5-Step Workflow**: Easy-to-use pipeline from video selection to final save.

## Setup Instructions
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the application:
   ```bash
   python helix_ultimate/main.py
   ```

## Model Download Guide
Models are automatically initialized with their standard architectures. For production use, weights are lazily loaded from HuggingFace or can be manually placed in the `./weights/` directory.

## Usage Walkthrough
1. **Dashboard**: View your hardware stats.
2. **Upscale**: Drag and drop a video, choose a model (e.g., ESRGAN for photorealism), set the scale factor, and start processing.
3. **Benchmark**: Run a benchmark to see which model performs best on your GPU.
4. **Settings**: Manually override device selection or adjust tiling settings for high-resolution tasks.
