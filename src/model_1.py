
# ============================================
# PROJET 7 - MODELE 1 : SmolVLM
# Première expérimentation
# ============================================

import torch
from transformers import AutoProcessor, AutoModelForMultimodalLM
from PIL import Image
import matplotlib.pyplot as plt
import os

# 1. Configuration
MODEL_ID = "HuggingFaceTB/SmolVLM-500M-Instruct"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

IMAGE_DIR = "data/images"

print("===== CONFIGURATION DU MODELE =====")
print("Modele :", MODEL_ID)
print("Device :", DEVICE)

if DEVICE == "cuda":
    print("GPU :", torch.cuda.get_device_name(0))



# ============================================
# 2. CHARGEMENT DU MODELE
# ============================================

print("\nChargement du modele SmolVLM...")

processor = AutoProcessor.from_pretrained(MODEL_ID)

model = AutoModelForMultimodalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
    _attn_implementation="eager"
).to(DEVICE)

model.eval()

print("Modele charge avec succes !")



# ============================================
# 3. TEST DU MODELE SUR UNE IMAGE
# ============================================

# Selectionner une image du dataset
image_name = "1000268201_693b08cb0e.jpg"

image_path = os.path.join(IMAGE_DIR, image_name)

# Charger l'image
image = Image.open(image_path).convert("RGB")

print("\nImage selectionnee :", image_name)

# Construire le message pour le VLM
messages = [
    {
        "role": "user",
        "content": [
            {"type": "image"},
            {
                "type": "text",
                "text": "Describe this image in one sentence."
            }
        ]
    }
]

# Preparer les entrees
prompt = processor.apply_chat_template(
    messages,
    add_generation_prompt=True
)

inputs = processor(
    text=prompt,
    images=[image],
    return_tensors="pt"
).to(DEVICE)

# Generer la legende
print("\nGeneration de la legende...")

with torch.inference_mode():
    generated_ids = model.generate(
        **inputs,
        max_new_tokens=80
    )

# Decoder le resultat
generated_text = processor.batch_decode(
    generated_ids[:, inputs["input_ids"].shape[1]:],
    skip_special_tokens=True
)[0].strip()

print("\n===== RESULTAT DU MODELE =====")
print(generated_text)
# =====================================================
# PROJET 7 : VLMs LEGERS
# MODELE 1 : SmolVLM-500M-Instruct
# =====================================================

import os
import torch
import matplotlib.pyplot as plt

from PIL import Image
from transformers import AutoProcessor, AutoModelForMultimodalLM


# =====================================================
# 1. CONFIGURATION
# =====================================================

MODEL_ID = "HuggingFaceTB/SmolVLM-500M-Instruct"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

IMAGE_DIR = "data/images"

print("=" * 50)
print("CONFIGURATION DU MODELE")
print("=" * 50)

print("Modele :", MODEL_ID)
print("Device :", DEVICE)

if DEVICE == "cuda":
    print("GPU :", torch.cuda.get_device_name(0))

    torch.cuda.empty_cache()


# =====================================================
# 2. CHARGEMENT DU MODELE
# =====================================================

print("\nChargement du modele SmolVLM...")

processor = AutoProcessor.from_pretrained(MODEL_ID)

model = AutoModelForMultimodalLM.from_pretrained(
    MODEL_ID,
    dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
    _attn_implementation="eager"
).to(DEVICE)

model.eval()

print("Modele charge avec succes !")


# =====================================================
# 3. SELECTION DE L'IMAGE
# =====================================================

image_name = "1000268201_693b08cb0e.jpg"

image_path = os.path.join(IMAGE_DIR, image_name)

if not os.path.exists(image_path):
    raise FileNotFoundError(
        f"Image introuvable : {image_path}"
    )

image = Image.open(image_path).convert("RGB")

print("\nImage selectionnee :", image_name)


# =====================================================
# 4. PREPARATION DU PROMPT
# =====================================================

messages = [
    {
        "role": "user",
        "content": [
            {"type": "image"},
            {
                "type": "text",
                "text": "Describe this image in one sentence."
            }
        ]
    }
]

prompt = processor.apply_chat_template(
    messages,
    add_generation_prompt=True
)

inputs = processor(
    text=prompt,
    images=[image],
    return_tensors="pt"
).to(DEVICE)


# =====================================================
# 5. GENERATION DE LA LEGENDE
# =====================================================

print("\nGeneration de la legende...")

if DEVICE == "cuda":
    torch.cuda.reset_peak_memory_stats()

with torch.inference_mode():

    generated_ids = model.generate(
        **inputs,
        max_new_tokens=80,
        do_sample=False
    )


# =====================================================
# 6. EXTRACTION DU TEXTE GENERE
# =====================================================

generated_text = processor.batch_decode(
    generated_ids[:, inputs["input_ids"].shape[1]:],
    skip_special_tokens=True
)[0].strip()

print("\n" + "=" * 50)
print("RESULTAT DU MODELE")
print("=" * 50)

print("\nImage :", image_name)
print("Legende generee :", generated_text)


# =====================================================
# 7. MESURE DE LA MEMOIRE GPU
# =====================================================

if DEVICE == "cuda":

    memory_used = torch.cuda.max_memory_allocated() / (1024 ** 3)

    print("\nMemoire GPU maximale utilisee :",
          round(memory_used, 3), "Go")


# =====================================================
# 8. VISUALISATION
# =====================================================

plt.figure(figsize=(9, 6))

plt.imshow(image)

plt.title(
    "SmolVLM - Image Captioning\n\n" + generated_text,
    fontsize=11
)

plt.axis("off")

plt.tight_layout()

plt.show()


# =====================================================
# FIN DU PROGRAMME
# =====================================================

print("\nExperimentation SmolVLM terminee !")


# Afficher l'image
plt.figure(figsize=(7, 5))
plt.imshow(image)
plt.title("Image analysee par SmolVLM")
plt.axis("off")
plt.show()
