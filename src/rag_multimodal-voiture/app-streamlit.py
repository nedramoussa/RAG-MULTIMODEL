"""Recherche multimodale de véhicules avec SigLIP2, ChromaDB et Google."""

import base64
import mimetypes
import os
import sys
from io import BytesIO
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

from index import (
    IMAGE_EXTENSIONS,
    IMAGES_DIR,
    PROJECT_ROOT,
    SIGLIP_MODEL,
    get_chroma_collection,
    index_images,
    match_probability,
    search_images,
    search_similar_images,
)

st.set_page_config(
    page_title="Recherche d'images de véhicules",
    page_icon="🔍",
    layout="wide",
)

load_dotenv(PROJECT_ROOT / ".env", override=True)
MODEL_ID = os.getenv("GOOGLE_MODEL_ID", "").strip() or "gemma-4-31b-it"


@st.cache_resource
def load_llm(model_id: str):
    return ChatGoogleGenerativeAI(
        model=model_id,
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        temperature=0,
    )


@st.cache_resource(show_spinner="Indexation des images...")
def init_index() -> int:
    return index_images()


def image_part(data: bytes, mime: str) -> dict:
    """Encode une image pour l'envoyer au modèle."""
    encoded = base64.b64encode(data).decode("ascii")
    return {
        "type": "image_url",
        "image_url": {"url": f"data:{mime};base64,{encoded}"},
    }


def file_part(path: str) -> dict:
    mime = mimetypes.guess_type(path)[0] or "image/jpeg"
    return image_part(Path(path).read_bytes(), mime)


def show_results(results: dict, *, text_query: bool) -> list[str]:
    """Affiche les photos retrouvées et retourne leurs chemins."""
    metadatas = (results.get("metadatas") or [[]])[0] or []

    if not metadatas:
        st.warning("Aucune image trouvée.")
        return []

    distances = results["distances"][0]
    st.subheader("Images retrouvées")
    paths = []

    for column, metadata, distance in zip(
        st.columns(len(metadatas)),
        metadatas,
        distances,
    ):
        path = metadata["path"]
        caption = f"{metadata['filename']} · cosinus {1 - distance:.3f}"

        if text_query:
            caption += f" · score SigLIP {match_probability(distance):.1%}"

        column.image(path, caption=caption)
        paths.append(path)

    return paths


def show_answer(prompt: str, image_parts: list[dict]) -> None:
    if not os.getenv("GOOGLE_API_KEY", "").strip():
        st.warning(
            "Ajoute GOOGLE_API_KEY dans le fichier .env pour obtenir "
            "une réponse rédigée."
        )
        return

    with st.spinner(f"Analyse avec {MODEL_ID}..."):
        try:
            content = [{"type": "text", "text": prompt}, *image_parts]
            response = load_llm(MODEL_ID).invoke(
                [HumanMessage(content=content)]
            )
        except Exception as error:
            if getattr(error, "code", None) == 503 or "503 UNAVAILABLE" in str(error):
                st.warning(
                    "Le modèle Google est temporairement surchargé. "
                    "Les images retrouvées restent disponibles ci-dessus."
                )
            else:
                st.error(f"Erreur du modèle : {error}")
            return

    answer = response.content

    if isinstance(answer, list):
        answer = "\n".join(
            block if isinstance(block, str) else block.get("text", "")
            for block in answer
            if isinstance(block, str)
            or (isinstance(block, dict) and block.get("type") == "text")
        )

    st.subheader("Réponse de l’assistant")
    st.markdown(answer or "Le modèle n’a renvoyé aucun texte.")


def text_search_tab(n_results: int) -> None:
    question = st.text_input(
        "Pose ta question",
        placeholder="Donne les voitures rouges",
    ).strip()

    if not question:
        return

    with st.spinner("Recherche des images les plus pertinentes..."):
        results = search_images(question, n_results)

    paths = show_results(results, text_query=True)
    if not paths:
        return

    prompt = (
        "Réponds en français à la question en t’appuyant sur les images "
        "du catalogue fournies. Mentionne uniquement les véhicules visibles "
        "qui correspondent à la demande. Si aucune image ne correspond, dis-le. "
        f"Question : {question}"
    )
    show_answer(prompt, [file_part(path) for path in paths])


def image_search_tab(n_results: int) -> None:
    uploaded = st.file_uploader(
        "Dépose une image de véhicule",
        type=[extension.lstrip(".") for extension in IMAGE_EXTENSIONS],
    )
    if uploaded is None:
        return

    question = st.text_input(
        "Question sur les images (facultatif)",
        placeholder="Quel véhicule ressemble le plus à mon image ?",
    ).strip()

    data = uploaded.getvalue()
    query_column, _ = st.columns([1, 3])
    query_column.image(data, caption="Image requête")

    with st.spinner("Recherche des images ressemblantes..."):
        with Image.open(BytesIO(data)) as image:
            results = search_similar_images(image, n_results)

    paths = show_results(results, text_query=False)
    if not paths:
        return

    instruction = question or (
        "Décris le type et la couleur du véhicule sur la première image, "
        "puis compare-le aux véhicules retrouvés."
    )
    prompt = (
        "La première image est celle de l’utilisateur. "
        "Les suivantes proviennent du catalogue. "
        f"{instruction} Réponds en français."
    )

    query_part = image_part(data, uploaded.type or "image/jpeg")
    show_answer(prompt, [query_part, *(file_part(path) for path in paths)])


def main() -> None:
    init_index()

    with st.sidebar:
        st.header("Paramètres")
        n_results = st.slider("Nombre d’images à retrouver", 1, 6, 3)
        st.caption(f"Recherche : `{SIGLIP_MODEL}` + ChromaDB")
        st.caption(f"Modèle de réponse : `{MODEL_ID}`")
        st.caption(f"Dossier source : `{IMAGES_DIR}`")

    st.title("🔍 Recherche d’images de véhicules")
    count_column, action_column = st.columns([3, 1])

    with action_column:
        if st.button("🔄 Réindexer les images", type="primary"):
            with st.spinner("Indexation en cours..."):
                added = index_images()
            st.success(f"{added} nouvelle(s) image(s) indexée(s)")

    total = get_chroma_collection().count()
    count_column.caption(f"{total} image(s) indexée(s)")

    if total == 0:
        st.warning(
            "Ajoute des photos .jpg, .jpeg, .png ou .webp dans le dossier "
            "indiqué à gauche, puis clique sur « Réindexer les images »."
        )
        return

    n_results = min(n_results, total)
    tab_text, tab_image = st.tabs(
        ["📝 Recherche par texte", "🖼️ Recherche par image"]
    )

    with tab_text:
        text_search_tab(n_results)

    with tab_image:
        image_search_tab(n_results)


if __name__ == "__main__":
    main()