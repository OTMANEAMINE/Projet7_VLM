

import torch
import os

from PIL import Image
from transformers import (
    AutoProcessor,
    AutoModelForMultimodalLM,
    BitsAndBytesConfig
)

# Configuration
MODEL_ID = "HuggingFaceTB/SmolVLM-500M-Instruct"
IMAGE_DIR = "data/images"
IMAGE_NAME = "1000268201_693b08cb0e.jpg"

print("=" * 50)
print("TEST SMOLVLM EN INT4")
print("=" * 50)

print("GPU :", torch.cuda.get_device_name(0))

# Configuration de la quantification INT4
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True
)

# Chargement du processeur
print("\nChargement du processeur...")
processor = AutoProcessor.from_pretrained(MODEL_ID)

# Chargement du modèle INT4
print("\nChargement du modele en INT4...")

model = AutoModelForMultimodalLM.from_pretrained(
    MODEL_ID,
    quantization_config=quantization_config,
    device_map="auto",
    _attn_implementation="eager"
)

model.eval()

print("Modele INT4 charge avec succes !")

# Chargement de l'image
image_path = os.path.join(IMAGE_DIR, IMAGE_NAME)

if not os.path.exists(image_path):
    raise FileNotFoundError(f"Image introuvable : {image_path}")

image = Image.open(image_path).convert("RGB")

# Préparation du prompt
messages = [{
    "role": "user",
    "content": [
        {"type": "image"},
        {
            "type": "text",
            "text": "Describe this image in one sentence."
        }
    ]
}]

prompt = processor.apply_chat_template(
    messages,
    add_generation_prompt=True
)

inputs = processor(
    text=prompt,
    images=[image],
    return_tensors="pt"
).to("cuda")

# Génération
print("\nGeneration de la legende INT4...")

torch.cuda.reset_peak_memory_stats()

with torch.inference_mode():
    generated_ids = model.generate(
        **inputs,
        max_new_tokens=80,
        do_sample=False
    )

generated_text = processor.batch_decode(
    generated_ids[:, inputs["input_ids"].shape[1]:],
    skip_special_tokens=True
)[0].strip()

# Mémoire GPU
memory_used = (
    torch.cuda.max_memory_allocated() / (1024 ** 3)
)

# Affichage des résultats
print("\n" + "=" * 50)
print("RESULTAT SMOLVLM INT4")
print("=" * 50)

print("Image :", IMAGE_NAME)
print("Legende :", generated_text)
print("Memoire GPU maximale :", round(memory_used, 3), "Go")

print("\nTest INT4 termine !")
