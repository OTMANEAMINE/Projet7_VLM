
import torch
import platform

print("===== PROJET 7 : VLM =====")

print("Python :", platform.python_version())
print("PyTorch :", torch.__version__)

if torch.cuda.is_available():

    print("GPU :", torch.cuda.get_device_name(0))

    memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)

    print("VRAM :", round(memory, 2), "Go")

else:
    print("GPU CUDA non disponible")
