from abc import ABC, abstractmethod
import torch
import os
from huggingface_hub import hf_hub_download

class BaseModel(ABC):
    def __init__(self, name, scale=4, device=None):
        self.name = name
        self.scale = scale
        self.device = device if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.weights_path = None

    @abstractmethod
    def load_model(self):
        """Load model weights and move to device."""
        pass

    @abstractmethod
    def upscale(self, lr_image):
        """
        Upscale a single image (numpy array or tensor).
        Returns upscaled image.
        """
        pass

    def download_weights(self, repo_id, filename, subfolder=None):
        weights_dir = os.path.join(os.getcwd(), "weights", self.name)
        os.makedirs(weights_dir, exist_ok=True)

        target_path = os.path.join(weights_dir, filename)
        if not os.path.exists(target_path):
            print(f"Downloading weights for {self.name} from {repo_id}...")
            target_path = hf_hub_download(repo_id=repo_id, filename=filename, subfolder=subfolder, local_dir=weights_dir)

        self.weights_path = target_path
        return target_path

    def unload(self):
        """Unload model from VRAM."""
        self.model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
