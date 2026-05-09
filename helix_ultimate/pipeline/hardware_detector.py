import torch
import GPUtil
import psutil
import platform

class HardwareDetector:
    @staticmethod
    def get_gpu_info():
        gpus = []
        try:
            device_count = torch.cuda.device_count()
            for i in range(device_count):
                props = torch.cuda.get_device_properties(i)
                gpus.append({
                    'id': i,
                    'name': props.name,
                    'total_vram': props.total_memory / (1024**3), # GB
                    'available_vram': torch.cuda.mem_get_info(i)[0] / (1024**3), # GB
                    'type': 'NVIDIA'
                })
        except Exception:
            pass

        # Fallback to GPUtil if torch.cuda fails or to get more info
        if not gpus:
            try:
                gpu_list = GPUtil.getGPUs()
                for i, gpu in enumerate(gpu_list):
                    gpus.append({
                        'id': i,
                        'name': gpu.name,
                        'total_vram': gpu.memoryTotal / 1024, # GB
                        'available_vram': gpu.memoryFree / 1024, # GB
                        'type': 'Other/Generic'
                    })
            except Exception:
                pass

        return gpus

    @staticmethod
    def get_cpu_info():
        return {
            'name': platform.processor(),
            'cores': psutil.cpu_count(logical=False),
            'threads': psutil.cpu_count(logical=True),
            'usage_percent': psutil.cpu_percent(interval=1)
        }

    @staticmethod
    def get_ram_info():
        mem = psutil.virtual_memory()
        return {
            'total': mem.total / (1024**3), # GB
            'available': mem.available / (1024**3), # GB
            'usage_percent': mem.percent
        }

    @classmethod
    def get_system_summary(cls):
        return {
            'gpus': cls.get_gpu_info(),
            'cpu': cls.get_cpu_info(),
            'ram': cls.get_ram_info(),
            'os': f"{platform.system()} {platform.release()}"
        }

    @staticmethod
    def select_best_device():
        if torch.cuda.is_available():
            return torch.device("cuda")
        # Add ROCm check if needed, though torch.cuda often covers it
        return torch.device("cpu")
