
import numpy as np
from sentence_transformers import SentenceTransformer

from chunker import chunk_documents
from loader import load_documents
from functools import lru_cache


MODEL_NAME = "all-MiniLM-L6-v2"
@lru_cache(maxsize=1)
def get_model():
    return SentenceTransformer(MODEL_NAME)


def retrieve_chunks(query, chunks, embeddings, top_k=5):
    """
    Retrieve the most relevant chunks using
    cosine similarity.
    """

    if not query.strip():
        raise ValueError("Query cannot be empty.")

    if len(chunks) != len(embeddings):
        raise ValueError(
            "Number of chunks and embeddings must match."
        )

    if not chunks:
        return []

    model = get_model() 

    query_embedding = model.encode(
        query,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    # Calculate cosine similarity
    similarities = np.dot(embeddings, query_embedding)

    # Get indices of highest similarity scores
    ranked_indices = np.argsort(similarities)[::-1]

    results = []

    for index in ranked_indices[:top_k]:

        result = {
            "chunk_id": chunks[index]["chunk_id"],
            "source": chunks[index]["source"],
            "text": chunks[index]["text"],
            "score": float(similarities[index])
        }

        results.append(result)

    return results


if __name__ == "__main__":

    # Load documents and create chunks
    documents = load_documents()
    chunks = chunk_documents(documents)

    # Load previously generated embeddings
    embeddings = np.load("data/embeddings.npy")

    # Ask a test question
    question = "What is digital marketing?"

    results = retrieve_chunks(
        question,
        chunks,
        embeddings,
        top_k=5
    )

    print("\nUser Question:", question)
    print("\nTop Retrieved Results:")

    for result in results:

        print("\n--------------------------")
        print("Chunk ID:", result["chunk_id"])
        print("Source:", result["source"])
        print("Similarity:", round(result["score"], 4))
        print("Content:", result["text"][:200])
