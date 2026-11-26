
# =====================================================
# PROJET 7 : TEST DU MODELE 2 EN INT4
# Qwen2.5-VL-3B-Instruct
# =====================================================

import os
import time
import torch

from transformers import (
    AutoProcessor,
    AutoModelForMultimodalLM,
    BitsAndBytesConfig
)

# =====================================================
# 1. CONFIGURATION
# =====================================================

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"

IMAGE_DIR = "data/images"
IMAGE_NAME = "1000268201_693b08cb0e.jpg"

print("=" * 55)
print("TEST QWEN2.5-VL EN INT4")
print("=" * 55)

print("GPU :", torch.cuda.get_device_name(0))


# =====================================================
# 2. CONFIGURATION DE LA QUANTIFICATION INT4
# =====================================================

quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True
)


# =====================================================
# 3. CHARGEMENT DU PROCESSEUR
# =====================================================

print("\nChargement du processeur...")

processor = AutoProcessor.from_pretrained(
    MODEL_ID,
    min_pixels=256 * 28 * 28,
    max_pixels=512 * 28 * 28
)


# =====================================================
# 4. CHARGEMENT DU MODELE INT4
# =====================================================

print("\nChargement de Qwen2.5-VL en INT4...")

model = AutoModelForMultimodalLM.from_pretrained(
    MODEL_ID,
    quantization_config=quantization_config,
    dtype=torch.float16,
    device_map="auto",
    low_cpu_mem_usage=True
)

model.eval()

print("Modele INT4 charge avec succes !")


# =====================================================
# 5. CHARGEMENT DE L'IMAGE
# =====================================================

image_path = os.path.join(IMAGE_DIR, IMAGE_NAME)

if not os.path.exists(image_path):
    raise FileNotFoundError(
        f"Image introuvable : {image_path}"
    )

print("\nImage selectionnee :", IMAGE_NAME)


# =====================================================
# 6. PREPARATION DU MESSAGE
# =====================================================

messages = [{
    "role": "user",
    "content": [
        {
            "type": "image",
            "image": image_path
        },
        {
            "type": "text",
            "text": "Describe this image in one sentence."
        }
    ]
}]

inputs = processor.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    return_dict=True,
    return_tensors="pt"
).to(model.device)


# =====================================================
# 7. GENERATION DE LA LEGENDE
# =====================================================

print("\nGeneration de la legende INT4...")

torch.cuda.reset_peak_memory_stats()
torch.cuda.synchronize()

start_time = time.perf_counter()

with torch.inference_mode():
    generated_ids = model.generate(
        **inputs,
        max_new_tokens=80,
        do_sample=False
    )

torch.cuda.synchronize()

inference_time = time.perf_counter() - start_time


# =====================================================
# 8. EXTRACTION DE LA REPONSE
# =====================================================

generated_ids_trimmed = [
    output_ids[len(input_ids):]
    for input_ids, output_ids in zip(
        inputs.input_ids,
        generated_ids
    )
]

generated_text = processor.batch_decode(
    generated_ids_trimmed,
    skip_special_tokens=True,
    clean_up_tokenization_spaces=False
)[0].strip()


# =====================================================
# 9. MESURE DE LA MEMOIRE GPU
# =====================================================

memory_used = (
    torch.cuda.max_memory_allocated() / (1024 ** 3)
)


# =====================================================
# 10. AFFICHAGE DES RESULTATS
# =====================================================

print("\n" + "=" * 55)
print("RESULTAT QWEN2.5-VL INT4")
print("=" * 55)

print("Image :", IMAGE_NAME)
print("Legende :", generated_text)

print("Temps de generation :",
      round(inference_time, 3), "secondes")

print("Memoire GPU maximale :",
      round(memory_used, 3), "Go")

print("\nTest Qwen INT4 termine !")
