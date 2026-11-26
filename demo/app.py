
import sys
import gc
import hashlib
import io
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

# --------------------------------------------------
# IMPORTATION DU SERVICE DES MODELES
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.model_service import (
    load_model,
    generate_caption,
    release_model
)


# --------------------------------------------------
# CONFIGURATION DE LA PAGE
# --------------------------------------------------

st.set_page_config(
    page_title="VLM Image Captioning",
    page_icon="🖼️",
    layout="wide"
)

st.title("🖼️ Vision Language Models")

st.subheader(
    "Génération automatique de descriptions d'images"
)

st.markdown("""
Cette application compare deux modèles de Vision-Language Models :
**SmolVLM-500M** et **Qwen2.5-VL-3B**, avec trois niveaux
de précision : FP16, INT8 et INT4.
""")

st.divider()


# --------------------------------------------------
# CONFIGURATION DU MODELE
# --------------------------------------------------

st.sidebar.header("⚙️ Configuration du modèle")

model_name = st.sidebar.selectbox(
    "Choisir le modèle",
    ["SmolVLM-500M", "Qwen2.5-VL-3B"]
)

precision = st.sidebar.selectbox(
    "Choisir la précision",
    ["FP16", "INT8", "INT4"]
)

st.sidebar.info(
    "Un seul modèle est chargé à la fois pour limiter "
    "la consommation de mémoire GPU."
)

st.sidebar.markdown("---")
st.sidebar.caption("Projet académique — EMSI | Flickr8K")


# --------------------------------------------------
# IMPORTATION DE L'IMAGE
# --------------------------------------------------

col1, col2 = st.columns(2)

with col1:

    st.subheader("📤 Importer une image")

    uploaded_file = st.file_uploader(
        "Choisissez une image",
        type=["jpg", "jpeg", "png"]
    )

    image = None
    image_hash = None

    if uploaded_file is not None:

        image_bytes = uploaded_file.getvalue()

        image_hash = hashlib.md5(image_bytes).hexdigest()

        image = Image.open(
            io.BytesIO(image_bytes)
        ).convert("RGB")

        st.image(
            image,
            caption="Image sélectionnée",
            use_container_width=True
        )


# --------------------------------------------------
# INVALIDATION DES ANCIENS RESULTATS SI IMAGE CHANGE
# --------------------------------------------------

if image_hash is not None:

    if st.session_state.get("current_image_hash") != image_hash:

        st.session_state["current_image_hash"] = image_hash

        st.session_state.pop("single_result", None)
        st.session_state.pop("comparison_results", None)

        st.session_state["comparison_image_hash"] = None


# --------------------------------------------------
# GENERATION D'UNE LEGENDE
# --------------------------------------------------

with col2:

    st.subheader("🤖 Résultat")

    if image is None:

        st.info("Importez une image pour commencer.")

    else:

        st.write("**Modèle :**", model_name)
        st.write("**Précision :**", precision)

        if st.button(
            "✨ Générer la description",
            type="primary",
            use_container_width=True
        ):

            try:

                with st.spinner(
                    f"Chargement de {model_name} en {precision}..."
                ):

                    load_model(model_name, precision)

                with st.spinner("Analyse de l'image en cours..."):

                    result = generate_caption(image)

                st.session_state["single_result"] = {
                    "image_hash": image_hash,
                    "model": model_name,
                    "precision": precision,
                    **result
                }

            except Exception as e:

                st.error(
                    f"Une erreur est survenue : {str(e)}"
                )

        # Afficher le résultat conservé dans la session
        single_result = st.session_state.get("single_result")

        if (
            single_result is not None
            and single_result["image_hash"] == image_hash
        ):

            st.success("Description générée avec succès !")

            st.markdown("### 📝 Description générée")

            st.write(single_result["caption"])

            st.markdown("### 📊 Performances")

            metric1, metric2 = st.columns(2)

            metric1.metric(
                "Temps d'inférence",
                f'{single_result["inference_time"]} s'
            )

            metric2.metric(
                "Mémoire GPU maximale",
                f'{single_result["gpu_memory"]} GB'
            )

            st.caption(
                f'{single_result["model"]} — '
                f'{single_result["precision"]}'
            )


# ==================================================
# COMPARAISON DYNAMIQUE DES SIX CONFIGURATIONS
# ==================================================

st.divider()

st.header("🔬 Comparaison sur votre image")

st.markdown("""
Les six configurations sont testées successivement sur la même image.
Le temps d'inférence et la mémoire GPU sont mesurés pendant chaque génération.
""")

configurations = [
    ("SmolVLM-500M", "FP16"),
    ("SmolVLM-500M", "INT8"),
    ("SmolVLM-500M", "INT4"),
    ("Qwen2.5-VL-3B", "FP16"),
    ("Qwen2.5-VL-3B", "INT8"),
    ("Qwen2.5-VL-3B", "INT4")
]

if image is None:

    st.info(
        "Importez une image pour lancer la comparaison."
    )

else:

    if st.button(
        "🚀 Comparer les 6 configurations",
        type="primary",
        use_container_width=True
    ):

        results = []

        progress = st.progress(0)
        status = st.empty()

        try:

            for i, (current_model, current_precision) in enumerate(
                configurations
            ):

                status.info(
                    f"Configuration {i + 1}/6 : "
                    f"{current_model} — {current_precision}"
                )

                # Chargement d'un seul modèle à la fois
                load_model(
                    current_model,
                    current_precision
                )

                # Génération sur la même image
                result = generate_caption(image)

                results.append({
                    "Modèle": current_model,
                    "Précision": current_precision,
                    "Description": result["caption"],
                    "Temps (s)": result["inference_time"],
                    "Mémoire GPU (GB)": result["gpu_memory"]
                })

                progress.progress((i + 1) / 6)

            st.session_state["comparison_results"] = results

            st.session_state["comparison_image_hash"] = image_hash

            status.success(
                "Les six configurations ont été testées avec succès !"
            )

        except Exception as e:

            st.error(
                f"Erreur pendant la comparaison : {str(e)}"
            )

            st.session_state.pop("comparison_results", None)
            st.session_state["comparison_image_hash"] = None

        finally:

            # Libérer le dernier modèle chargé
            release_model()

            gc.collect()


# --------------------------------------------------
# AFFICHAGE DES RESULTATS DE LA COMPARAISON
# --------------------------------------------------

comparison_results = st.session_state.get(
    "comparison_results"
)

if (
    image_hash is not None
    and comparison_results is not None
    and st.session_state.get("comparison_image_hash") == image_hash
):

    df_comparison = pd.DataFrame(comparison_results)

    st.subheader("📊 Résultats des six configurations")

    st.dataframe(
        df_comparison[
            [
                "Modèle",
                "Précision",
                "Temps (s)",
                "Mémoire GPU (GB)"
            ]
        ],
        use_container_width=True,
        hide_index=True
    )

    st.subheader("📝 Descriptions générées")

    for _, row in df_comparison.iterrows():

        with st.expander(
            f'{row["Modèle"]} — {row["Précision"]}'
        ):

            st.write(row["Description"])

    # Graphiques
    st.subheader("📈 Analyse des performances")

    df_comparison["Configuration"] = (
        df_comparison["Modèle"].replace({
            "SmolVLM-500M": "Smol",
            "Qwen2.5-VL-3B": "Qwen"
        })
        + "-"
        + df_comparison["Précision"]
    )

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("#### ⏱️ Temps d'inférence")

        st.bar_chart(
            df_comparison.set_index("Configuration")[
                ["Temps (s)"]
            ]
        )

    with col2:

        st.markdown("#### 💾 Mémoire GPU")

        st.bar_chart(
            df_comparison.set_index("Configuration")[
                ["Mémoire GPU (GB)"]
            ]
        )

    # Synthèse dynamique
    st.subheader("🏆 Meilleures performances sur cette image")

    fastest = df_comparison.loc[
        df_comparison["Temps (s)"].idxmin()
    ]

    lowest_memory = df_comparison.loc[
        df_comparison["Mémoire GPU (GB)"].idxmin()
    ]

    col1, col2 = st.columns(2)

    col1.metric(
        "Configuration la plus rapide",
        f'{fastest["Temps (s)"]:.2f} s',
        f'{fastest["Modèle"]} — {fastest["Précision"]}'
    )

    col2.metric(
        "Consommation mémoire minimale",
        f'{lowest_memory["Mémoire GPU (GB)"]:.2f} GB',
        f'{lowest_memory["Modèle"]} — {lowest_memory["Précision"]}'
    )


# ==================================================
# EVALUATION EXPERIMENTALE SUR 100 IMAGES
# ==================================================

st.divider()

st.header("📚 Évaluation expérimentale — Flickr8K")

st.markdown("""
Cette section présente les résultats de notre évaluation
sur les 100 premières images sélectionnées de Flickr8K.
Ces résultats sont indépendants de l'image importée dans l'application.
""")

evaluation_data = [
    ["SmolVLM-500M", "FP16", 0.4159, 0.0900, 0.3770],
    ["SmolVLM-500M", "INT8", 0.4454, 0.1142, 0.4016],
    ["SmolVLM-500M", "INT4", 0.4645, 0.1083, 0.4143],
    ["Qwen2.5-VL-3B", "FP16", 0.6390, 0.2200, 0.5367],
    ["Qwen2.5-VL-3B", "INT8", 0.6186, 0.2056, 0.5152],
    ["Qwen2.5-VL-3B", "INT4", 0.6294, 0.2036, 0.5320]
]

df_evaluation = pd.DataFrame(
    evaluation_data,
    columns=[
        "Modèle",
        "Précision",
        "BLEU-1",
        "BLEU-4",
        "ROUGE-L"
    ]
)

st.subheader("Tableau des scores")

st.dataframe(
    df_evaluation,
    use_container_width=True,
    hide_index=True
)

st.subheader("📈 Comparaison des métriques de qualité")

metric_choice = st.selectbox(
    "Choisir une métrique",
    ["BLEU-1", "BLEU-4", "ROUGE-L"]
)

df_quality = df_evaluation.copy()

df_quality["Configuration"] = (
    df_quality["Modèle"].replace({
        "SmolVLM-500M": "Smol",
        "Qwen2.5-VL-3B": "Qwen"
    })
    + "-"
    + df_quality["Précision"]
)

st.bar_chart(
    df_quality.set_index("Configuration")[
        [metric_choice]
    ]
)


# --------------------------------------------------
# SYNTHESE DE L'EVALUATION EXPERIMENTALE
# --------------------------------------------------

st.subheader("🏆 Synthèse de l'évaluation")

best_bleu1 = df_evaluation.loc[
    df_evaluation["BLEU-1"].idxmax()
]

best_bleu4 = df_evaluation.loc[
    df_evaluation["BLEU-4"].idxmax()
]

best_rouge = df_evaluation.loc[
    df_evaluation["ROUGE-L"].idxmax()
]

col1, col2, col3 = st.columns(3)

col1.metric(
    "Meilleur BLEU-1",
    f'{best_bleu1["BLEU-1"]:.4f}',
    f'{best_bleu1["Modèle"]} {best_bleu1["Précision"]}'
)

col2.metric(
    "Meilleur BLEU-4",
    f'{best_bleu4["BLEU-4"]:.4f}',
    f'{best_bleu4["Modèle"]} {best_bleu4["Précision"]}'
)

col3.metric(
    "Meilleur ROUGE-L",
    f'{best_rouge["ROUGE-L"]:.4f}',
    f'{best_rouge["Modèle"]} {best_rouge["Précision"]}'
)


# --------------------------------------------------
# PIED DE PAGE
# --------------------------------------------------

st.divider()

st.caption(
    "Projet académique — EMSI | Comparaison de VLM | Flickr8K"
)
