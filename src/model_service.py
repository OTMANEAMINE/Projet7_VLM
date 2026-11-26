
import gc
import time

import torch
from PIL import Image
from transformers import (
    AutoProcessor,
    AutoModelForMultimodalLM,
    BitsAndBytesConfig
)


# Identifiants des modèles
MODELS = {
    "SmolVLM-500M": "HuggingFaceTB/SmolVLM-500M-Instruct",
    "Qwen2.5-VL-3B": "Qwen/Qwen2.5-VL-3B-Instruct"
}

# Modèle actuellement chargé
CURRENT_MODEL = None
CURRENT_PROCESSOR = None
CURRENT_KEY = None


def release_model():
    """Libère le modèle actuellement chargé."""
    global CURRENT_MODEL, CURRENT_PROCESSOR, CURRENT_KEY

    if CURRENT_MODEL is not None:
        del CURRENT_MODEL
        del CURRENT_PROCESSOR

    CURRENT_MODEL = None
    CURRENT_PROCESSOR = None
    CURRENT_KEY = None

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_model(model_name, precision):
    """Charge un seul modèle avec la précision choisie."""
    global CURRENT_MODEL, CURRENT_PROCESSOR, CURRENT_KEY

    key = (model_name, precision)

    # Éviter de recharger le même modèle
    if CURRENT_KEY == key and CURRENT_MODEL is not None:
        return CURRENT_MODEL, CURRENT_PROCESSOR

    # Libérer l'ancien modèle avant d'en charger un autre
    release_model()

    model_id = MODELS[model_name]

    print(f"Chargement de {model_name} en {precision}...")

    # Configuration de quantification
    quantization_config = None

    if precision == "INT8":
        quantization_config = BitsAndBytesConfig(
            load_in_8bit=True
        )

    elif precision == "INT4":
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True
        )

    # Chargement du processeur
    if model_name == "Qwen2.5-VL-3B":
        processor = AutoProcessor.from_pretrained(
            model_id,
            min_pixels=256 * 28 * 28,
            max_pixels=512 * 28 * 28
        )
    else:
        processor = AutoProcessor.from_pretrained(model_id)

    # Paramètres de chargement
    load_kwargs = {
        "dtype": torch.float16,
        "device_map": "auto",
        "low_cpu_mem_usage": True
    }

    if quantization_config is not None:
        load_kwargs["quantization_config"] = quantization_config

    # Chargement du modèle
    model = AutoModelForMultimodalLM.from_pretrained(
        model_id,
        **load_kwargs
    )

    model.eval()

    CURRENT_MODEL = model
    CURRENT_PROCESSOR = processor
    CURRENT_KEY = key

    print("Modèle chargé avec succès.")

    return model, processor


def generate_caption(image):
    """Génère une légende à partir d'une image."""

    if CURRENT_MODEL is None or CURRENT_PROCESSOR is None:
        raise RuntimeError("Veuillez d'abord charger un modèle.")

    image = image.convert("RGB")

    model_name = CURRENT_KEY[0]
    model = CURRENT_MODEL
    processor = CURRENT_PROCESSOR

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    start_time = time.perf_counter()

    with torch.inference_mode():

        # Cas 1 : SmolVLM
        if model_name == "SmolVLM-500M":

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
            ).to(model.device)

            generated_ids = model.generate(
                **inputs,
                max_new_tokens=80,
                do_sample=False
            )

            caption = processor.batch_decode(
                generated_ids[:, inputs["input_ids"].shape[1]:],
                skip_special_tokens=True
            )[0].strip()

        # Cas 2 : Qwen2.5-VL
        else:

            messages = [{
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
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

            generated_ids = model.generate(
                **inputs,
                max_new_tokens=80,
                do_sample=False
            )

            generated_ids_trimmed = [
                output_ids[len(input_ids):]
                for input_ids, output_ids in zip(
                    inputs.input_ids,
                    generated_ids
                )
            ]

            caption = processor.batch_decode(
                generated_ids_trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False
            )[0].strip()

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        gpu_memory = torch.cuda.max_memory_allocated() / (1024 ** 3)
    else:
        gpu_memory = 0

    inference_time = time.perf_counter() - start_time

    return {
        "caption": caption,
        "inference_time": round(inference_time, 2),
        "gpu_memory": round(gpu_memory, 2)
    }
