# Documentation technique

## Projet
Comparaison de modeles Vision-Language Models (VLM) pour la generation automatique de descriptions d'images.

## Modeles utilises
- SmolVLM-500M-Instruct
- Qwen2.5-VL-3B-Instruct

## Dataset
Flickr8K : environ 8 000 images accompagnees de cinq descriptions de reference par image.

## Methodologie
- Comparaison de deux modeles VLM.
- Evaluation en FP16, INT8 et INT4.
- Generation de descriptions sur un meme echantillon d'images.
- Mesures : BLEU-1, BLEU-4, ROUGE-L, temps d'inference et memoire GPU.

## Application
Une interface Streamlit permet de charger une image, choisir un modele et une precision, puis generer une description.
