
import os
import torch
import matplotlib.pyplot as plt
from PIL import Image
from transformers import (
    AutoProcessor,
    AutoModelForMultimodalLM,
    BitsAndBytesConfig
)

MODEL_ID = "HuggingFaceTB/SmolVLM-500M-Instruct"
IMAGE_DIR = "data/images"
IMAGE_NAME = "1000268201_693b08cb0e.jpg"

print("GPU :", torch.cuda.get_device_name(0))

# Configuration INT8
quantization_config = BitsAndBytesConfig(load_in_8bit=True)

print("\nChargement du modele INT8...")
processor = AutoProcessor.from_pretrained(MODEL_ID)

model = AutoModelForMultimodalLM.from_pretrained(
    MODEL_ID,
    quantization_config=quantization_config,
    device_map="auto",
    _attn_implementation="eager"
)
model.eval()

print("Modele INT8 charge !")

# Chargement de l'image
image_path = os.path.join(IMAGE_DIR, IMAGE_NAME)
image = Image.open(image_path).convert("RGB")

# Préparation du prompt
messages = [{
    "role": "user",
    "content": [
        {"type": "image"},
        {"type": "text", "text": "Describe this image in one sentence."}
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
print("\nGeneration de la legende INT8...")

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

memory_used = torch.cuda.max_memory_allocated() / (1024 ** 3)

print("\n========== RESULTAT INT8 ==========")
print("Image :", IMAGE_NAME)
print("Legende :", generated_text)
print("Memoire GPU maximale :", round(memory_used, 3), "Go")

# Affichage
plt.figure(figsize=(9, 6))
plt.imshow(image)
plt.title("SmolVLM INT8\n" + generated_text)
plt.axis("off")
plt.tight_layout()
plt.show()
