
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from loader import load_documents
from chunker import chunk_documents


MODEL_NAME = "all-MiniLM-L6-v2"


def embed_chunks(chunks):
    """
    Convert document chunks into numerical vectors.
    """

    if not chunks:
        raise ValueError("No chunks available for embedding.")

    model = SentenceTransformer(MODEL_NAME)

    texts = [chunk["text"] for chunk in chunks]

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return embeddings


def save_embeddings(embeddings, folder="data"):
    """
    Save embedding vectors as a NumPy file.
    """

    output_folder = Path(folder)
    output_folder.mkdir(parents=True, exist_ok=True)

    output_path = output_folder / "embeddings.npy"

    np.save(output_path, embeddings)

    print(f"Embeddings saved to: {output_path}")


if __name__ == "__main__":

    documents = load_documents()

    chunks = chunk_documents(documents)

    embeddings = embed_chunks(chunks)

    save_embeddings(embeddings)

    print("\nEmbedding generation successful!")
    print("Total chunks:", len(chunks))
    print("Embedding shape:", embeddings.shape)
    print("Vector dimensions:", embeddings.shape[1])
