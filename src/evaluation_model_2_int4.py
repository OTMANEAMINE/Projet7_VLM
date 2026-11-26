
# =====================================================
# PROJET 7 : EVALUATION DU MODELE 2 EN INT4
# Qwen2.5-VL-3B-Instruct sur 100 images Flickr8k
# =====================================================

import os
import time
import torch
import pandas as pd

from transformers import (
    AutoProcessor,
    AutoModelForMultimodalLM,
    BitsAndBytesConfig
)

from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer


# =====================================================
# 1. CONFIGURATION
# =====================================================

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"

IMAGE_DIR = "data/images"
CAPTION_FILE = "data/captions_clean.csv"

OUTPUT_DIR = "results/captions"
OUTPUT_FILE = os.path.join(
    OUTPUT_DIR, "qwen_int4_results.csv"
)

N_IMAGES = 100

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 55)
print("EVALUATION DE QWEN2.5-VL EN INT4")
print("=" * 55)

print("GPU :", torch.cuda.get_device_name(0))


# =====================================================
# 2. CHARGEMENT DU DATASET
# =====================================================

print("\nChargement du dataset...")

df = pd.read_csv(CAPTION_FILE)

grouped = df.groupby("image")["caption"].apply(list)

selected_images = grouped.head(N_IMAGES)

print("Nombre d'images selectionnees :", len(selected_images))


# =====================================================
# 3. CHARGEMENT DU MODELE EN INT4
# =====================================================

print("\nChargement de Qwen2.5-VL en INT4...")

processor = AutoProcessor.from_pretrained(
    MODEL_ID,
    min_pixels=256 * 28 * 28,
    max_pixels=512 * 28 * 28
)

quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True
)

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
# 4. PREPARATION DES METRIQUES
# =====================================================

smooth = SmoothingFunction().method1

rouge = rouge_scorer.RougeScorer(
    ["rougeL"],
    use_stemmer=True
)

results = []

torch.cuda.reset_peak_memory_stats()


# =====================================================
# 5. EVALUATION SUR 100 IMAGES
# =====================================================

for index, (image_name, references) in enumerate(
    selected_images.items(), start=1
):

    image_path = os.path.join(IMAGE_DIR, image_name)

    if not os.path.exists(image_path):
        print("Image introuvable :", image_name)
        continue

    # Préparation du message
    messages = [{
        "role": "user",
        "content": [
            {"type": "image", "image": image_path},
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

    # Génération et mesure du temps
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

    # Extraire uniquement la réponse
    generated_ids_trimmed = [
        output_ids[len(input_ids):]
        for input_ids, output_ids in zip(
            inputs.input_ids, generated_ids
        )
    ]

    prediction = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False
    )[0].strip()

    # Préparation des références
    references_tokens = [
        ref.lower().split() for ref in references
    ]

    prediction_tokens = prediction.lower().split()

    # BLEU-1
    bleu1 = sentence_bleu(
        references_tokens,
        prediction_tokens,
        weights=(1, 0, 0, 0),
        smoothing_function=smooth
    )

    # BLEU-4
    bleu4 = sentence_bleu(
        references_tokens,
        prediction_tokens,
        weights=(0.25, 0.25, 0.25, 0.25),
        smoothing_function=smooth
    )

    # ROUGE-L : meilleure correspondance parmi les 5 références
    rouge_scores = [
        rouge.score(ref, prediction)["rougeL"].fmeasure
        for ref in references
    ]

    rouge_l = max(rouge_scores)

    results.append({
        "image": image_name,
        "prediction": prediction,
        "reference_1": references[0],
        "reference_2": references[1],
        "reference_3": references[2],
        "reference_4": references[3],
        "reference_5": references[4],
        "BLEU_1": bleu1,
        "BLEU_4": bleu4,
        "ROUGE_L": rouge_l,
        "inference_time": inference_time
    })

    print(
        f"[{index}/{len(selected_images)}] "
        f"{image_name} | "
        f"BLEU-1: {bleu1:.3f} | "
        f"ROUGE-L: {rouge_l:.3f} | "
        f"Temps: {inference_time:.2f}s"
    )


# =====================================================
# 6. SAUVEGARDE DES RESULTATS
# =====================================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)


# =====================================================
# 7. RESULTATS FINAUX
# =====================================================

print("\n" + "=" * 55)
print("RESULTATS FINAUX DE QWEN2.5-VL INT4")
print("=" * 55)

if len(results_df) > 0:

    print("Images traitees :", len(results_df))

    print("BLEU-1 moyen :",
          round(results_df["BLEU_1"].mean(), 4))

    print("BLEU-4 moyen :",
          round(results_df["BLEU_4"].mean(), 4))

    print("ROUGE-L moyen :",
          round(results_df["ROUGE_L"].mean(), 4))

    print("Temps moyen par image :",
          round(results_df["inference_time"].mean(), 3),
          "secondes")

    memory = (
        torch.cuda.max_memory_allocated() / (1024 ** 3)
    )

    print("Memoire GPU maximale :",
          round(memory, 3), "Go")

    print("\nFichier sauvegarde :", OUTPUT_FILE)

else:
    print("Aucun resultat disponible.")

print("\nEvaluation Qwen INT4 terminee !")
