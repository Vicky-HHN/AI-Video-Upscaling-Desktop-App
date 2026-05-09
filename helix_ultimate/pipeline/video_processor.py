import cv2
import os
import subprocess

class VideoProcessor:
    def __init__(self, ffmpeg_path="ffmpeg"):
        self.ffmpeg_path = ffmpeg_path

    def get_video_info(self, video_path):
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return None

        info = {
            'fps': cap.get(cv2.CAP_PROP_FPS),
            'frame_count': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            'duration': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) / cap.get(cv2.CAP_PROP_FPS) if cap.get(cv2.CAP_PROP_FPS) > 0 else 0,
            'file_size': os.path.getsize(video_path) / (1024 * 1024) # MB
        }
        cap.release()
        return info

    def extract_frames(self, video_path, output_dir):
        os.makedirs(output_dir, exist_ok=True)
        # Using OpenCV for frame extraction is often easier for local processing
        cap = cv2.VideoCapture(video_path)
        count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            cv2.imwrite(os.path.join(output_dir, f"frame_{count:06d}.png"), frame)
            count += 1
        cap.release()
        return count

    def combine_frames(self, frames_dir, audio_video_path, output_path, fps, codec='libx264'):
        # Use FFmpeg to combine frames and re-mux audio
        # ffmpeg -y -framerate {fps} -i {frames_dir}/frame_%06d.png -i {audio_video_path} -map 0:v:0 -map 1:a:0? -c:v {codec} -pix_fmt yuv420p {output_path}

        cmd = [
            self.ffmpeg_path,
            '-y',
            '-framerate', str(fps),
            '-i', os.path.join(frames_dir, 'frame_%06d.png'),
            '-i', audio_video_path,
            '-map', '0:v:0',
            '-map', '1:a:0?', # Optional audio
            '-c:v', codec,
            '-pix_fmt', 'yuv420p',
            output_path
        ]

        try:
            subprocess.run(cmd, check=True, capture_output=True)
            return True
        except subprocess.CalledProcessError as e:
            print(f"FFmpeg error: {e}")
            return False
