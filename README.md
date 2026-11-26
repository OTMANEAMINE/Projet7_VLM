# 🖼️ Projet 7 — Vision Language Models (VLMs) légers pour l'Image Captioning

## 1. Présentation du projet

Ce projet consiste à étudier et comparer deux modèles de **Vision Language Models (VLMs)** capables de comprendre le contenu d'une image et de générer automatiquement une description textuelle (*Image Captioning*).

L'objectif principal est d'analyser l'influence de la quantification sur les performances des modèles, en comparant trois niveaux de précision :

- **FP16** : précision flottante sur 16 bits.
- **INT8** : quantification sur 8 bits.
- **INT4** : quantification sur 4 bits.

Deux modèles sont étudiés :

- **SmolVLM-500M-Instruct**
- **Qwen2.5-VL-3B-Instruct**

Le projet comprend une évaluation quantitative sur le dataset Flickr8K ainsi qu'une application interactive développée avec Streamlit.

## 2. Objectifs

- Tester deux modèles VLM sur un même jeu de données.
- Comparer leurs performances en FP16, INT8 et INT4.
- Évaluer la qualité des descriptions générées.
- Mesurer le temps d'inférence et la consommation de mémoire GPU.
- Étudier le compromis entre qualité, rapidité et consommation mémoire.
- Développer une application interactive permettant de générer et comparer des descriptions d'images.

## 3. Technologies utilisées

| Domaine | Technologies |
|---|---|
| Langage | Python 3.12 |
| Deep Learning | PyTorch |
| Modèles VLM | Hugging Face Transformers |
| Quantification | BitsAndBytes |
| Traitement d'images | Pillow |
| Manipulation des données | Pandas, NumPy |
| Évaluation | NLTK, ROUGE |
| Interface interactive | Streamlit |
| Visualisation | Matplotlib |
| Dataset | Flickr8K |
| Environnement | VS Code, CUDA |

## 4. Modèles étudiés

### SmolVLM-500M-Instruct

- Identifiant : `HuggingFaceTB/SmolVLM-500M-Instruct`
- Modèle léger de vision-langage.
- Utilisé pour générer automatiquement des descriptions d'images.
- Testé en FP16, INT8 et INT4.

### Qwen2.5-VL-3B-Instruct

- Identifiant : `Qwen/Qwen2.5-VL-3B-Instruct`
- Modèle vision-langage de 3 milliards de paramètres.
- Utilisé pour la génération de descriptions d'images.
- Testé en FP16, INT8 et INT4.

## 5. Dataset : Flickr8K

Le projet utilise le dataset **Flickr8K**, destiné aux tâches de génération automatique de descriptions d'images.

Caractéristiques du dataset :

- 8 091 images.
- 40 455 descriptions humaines.
- 5 descriptions de référence par image.

Pour l'évaluation expérimentale, un sous-ensemble de **100 images** a été utilisé. Les mêmes images ont été conservées pour les six configurations afin de permettre une comparaison cohérente.

Les images sont accompagnées de descriptions humaines qui servent de références pour évaluer les légendes générées par les modèles.

## 6. Méthodologie d'évaluation

Les modèles sont évalués selon trois métriques de qualité :

- **BLEU-1** : mesure le chevauchement des unigrammes entre la description générée et les références.
- **BLEU-4** : mesure le chevauchement des séquences de quatre mots.
- **ROUGE-L** : mesure la similarité fondée sur la