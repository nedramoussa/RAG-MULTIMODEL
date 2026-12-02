"""Indexation et recherche d'images avec SigLIP2 et ChromaDB."""

from functools import lru_cache
from pathlib import Path

import chromadb
import open_clip
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
IMAGES_DIR = PROJECT_ROOT / "images"
DB_DIR = PROJECT_ROOT / "chroma_siglip2_db"

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")
SIGLIP_MODEL = "ViT-B-16-SigLIP2"
SIGLIP_PRETRAINED = "webli"
COLLECTION_NAME = "vehicules_siglip2"


@lru_cache
def load_siglip_model():
    """Charge le modèle, le prétraitement des images et le tokenizer."""
    model, _, preprocess = open_clip.create_model_and_transforms(
        SIGLIP_MODEL,
        pretrained=SIGLIP_PRETRAINED,
    )
    model.eval()
    return model, preprocess, open_clip.get_tokenizer(SIGLIP_MODEL)


@lru_cache
def get_chroma_collection() -> chromadb.Collection:
    """Ouvre la collection persistante configurée en distance cosinus."""
    client = chromadb.PersistentClient(path=str(DB_DIR))
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


@torch.no_grad()
def embed_image(img: Image.Image) -> list[float]:
    model, preprocess, _ = load_siglip_model()
    tensor = preprocess(img.convert("RGB")).unsqueeze(0)
    features = model.encode_image(tensor)
    return torch.nn.functional.normalize(features, dim=-1)[0].tolist()


@torch.no_grad()
def embed_text(text: str) -> list[float]:
    model, _, tokenizer = load_siglip_model()
    features = model.encode_text(tokenizer([text]))
    return torch.nn.functional.normalize(features, dim=-1)[0].tolist()


@torch.no_grad()
def match_probability(distance: float) -> float:
    """Calcule le score sigmoïde SigLIP pour une paire texte-image."""
    model, _, _ = load_siglip_model()
    similarity = 1.0 - distance
    logit = similarity * model.logit_scale.exp() + model.logit_bias
    return torch.sigmoid(logit).item()


def index_images() -> int:
    """Indexe les nouvelles images de images/ et de ses sous-dossiers."""
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    collection = get_chroma_collection()
    existing = collection.get(include=["metadatas"])
    existing_ids = set(existing["ids"])
    existing_paths = {
        Path(metadata["path"]).resolve()
        for metadata in (existing["metadatas"] or [])
        if metadata and metadata.get("path")
    }

    indexed = 0

    for file_path in sorted(IMAGES_DIR.rglob("*")):
        if not file_path.is_file():
            continue
        if file_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        relative_path = file_path.relative_to(IMAGES_DIR).as_posix()
        doc_id = f"img_{relative_path}"
        if doc_id in existing_ids or file_path.resolve() in existing_paths:
            continue

        with Image.open(file_path) as img:
            embedding = embed_image(img)

        collection.add(
            ids=[doc_id],
            embeddings=[embedding],
            metadatas=[{
                "filename": file_path.name,
                "path": str(file_path),
            }],
        )
        indexed += 1

    return indexed


def search_images(query: str, n_results: int = 3) -> dict:
    """Retrouve les images les plus proches d'une requête texte."""
    return get_chroma_collection().query(
        query_embeddings=[embed_text(query)],
        n_results=n_results,
        include=["metadatas", "distances"],
    )


def search_similar_images(img: Image.Image, n_results: int = 3) -> dict:
    """Retrouve les images les plus proches d'une image requête."""
    return get_chroma_collection().query(
        query_embeddings=[embed_image(img)],
        n_results=n_results,
        include=["metadatas", "distances"],
    )


def main() -> None:
    print(f"Dossier source : {IMAGES_DIR}")
    print(f"{index_images()} nouvelle(s) image(s) indexée(s)")

    total = get_chroma_collection().count()
    print(f"Total dans ChromaDB : {total}")

    if total == 0:
        print("Ajoute des photos .jpg, .jpeg, .png ou .webp dans le dossier source.")


if __name__ == "__main__":
    main()