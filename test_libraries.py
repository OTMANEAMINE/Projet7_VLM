
import torch
import transformers
import accelerate
import bitsandbytes
import PIL
import streamlit
import evaluate

print("===== VERIFICATION DES BIBLIOTHEQUES =====")

print("PyTorch :", torch.__version__)
print("Transformers :", transformers.__version__)
print("Accelerate :", accelerate.__version__)

print("CUDA disponible :", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU :", torch.cuda.get_device_name(0))

print("\nToutes les bibliotheques sont importees !")
