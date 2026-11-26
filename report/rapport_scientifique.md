# Rapport scientifique

## Titre
Comparaison de modèles Vision-Language Models légers pour la génération automatique de descriptions d'images.

## 1. Introduction
Présentation du problème de génération automatique de descriptions d'images et des modèles Vision-Language Models.

## 2. Objectifs
Comparer deux modèles VLM selon leur qualité de génération, leur temps d'inférence et leur consommation mémoire.

## 3. Dataset
Présentation du dataset Flickr8K et de l'échantillon de 100 images utilisé pour les expérimentations.

## 4. Modèles étudiés
- SmolVLM-500M-Instruct
- Qwen2.5-VL-3B-Instruct

## 5. Protocole expérimental
Comparaison des configurations FP16, INT8 et INT4 sur les mêmes images.

## 6. Résultats et discussion
Analyse des métriques BLEU-1, BLEU-4, ROUGE-L, du temps d'inférence et de la mémoire GPU.

## 7. Limites
Discussion des limites liées à la taille de l'échantillon et à l'environnement matériel.

## 8. Conclusion
Synthèse des résultats et perspectives d'amélioration.
