
import os
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

# ==========================================
# PROJET 7 - EXPLORATION DU DATASET FLICKR8K
# ==========================================

IMAGE_DIR = "data/images"
CAPTION_FILE = "data/captions.txt"

# 1. Chargement des annotations
df = pd.read_csv(
    CAPTION_FILE,
    sep=",",
    header=0,
    names=["image", "caption"],
    on_bad_lines="skip"
)

# 2. Nettoyage des données
df["image"] = df["image"].astype(str).str.strip()
df["caption"] = df["caption"].astype(str).str.strip()

df = df.dropna()
df = df[
    (df["image"] != "") &
    (df["caption"] != "")
]

# 3. Vérification des images disponibles
available_images = {
    f for f in os.listdir(IMAGE_DIR)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
}

df = df[df["image"].isin(available_images)].copy()

# 4. Informations générales
print("===== INFORMATIONS DU DATASET =====")

print("Nombre total de légendes :", len(df))
print("Nombre d'images :", df["image"].nunique())

captions_per_image = df.groupby("image").size()

print("Nombre moyen de légendes par image :",
      round(captions_per_image.mean(), 2))

print("\nDistribution des légendes :")
print(captions_per_image.value_counts().sort_index())

# 5. Exemples de légendes
print("\n===== EXEMPLES DE LEGENDES =====")

for _, row in df.head(10).iterrows():
    print("\nImage :", row["image"])
    print("Légende :", row["caption"])

# 6. Visualisation de quatre images
sample_images = df["image"].drop_duplicates().head(4)

fig, axes = plt.subplots(2, 2, figsize=(12, 9))

for ax, image_name in zip(axes.flat, sample_images):

    image_path = os.path.join(IMAGE_DIR, image_name)

    image = Image.open(image_path).convert("RGB")

    captions = df[df["image"] == image_name]["caption"]

    ax.imshow(image)
    ax.set_title(captions.iloc[0][:80], fontsize=9)
    ax.axis("off")

plt.suptitle("Exemples du dataset Flickr8k")
plt.tight_layout()

# Sauvegarder les données nettoyées
df.to_csv("data/captions_clean.csv", index=False)

print("\nDataset nettoye sauvegarde dans data/captions_clean.csv")

# Afficher les images à la fin
plt.show()

print("\nDataset nettoye sauvegarde dans data/captions_clean.csv")
