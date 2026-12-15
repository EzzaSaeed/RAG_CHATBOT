
def chunk_documents(documents, chunk_size=800, overlap=150):
    """
    Split documents into smaller chunks.

    Each chunk keeps its original source
    and receives a unique chunk ID.
    """

    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "Overlap must be non-negative and smaller than chunk size."
        )

    all_chunks = []

    step = chunk_size - overlap

    for document in documents:

        text = document["text"]
        source = document["source"]

        start = 0
        chunk_number = 0

        while start < len(text):

            end = start + chunk_size

            chunk_text = text[start:end]

            chunk = {
                "chunk_id": f"{source}_chunk_{chunk_number}",
                "source": source,
                "text": chunk_text
            }

            all_chunks.append(chunk)

            chunk_number += 1
            start += step

    return all_chunks


if __name__ == "__main__":
    from loader import load_documents

    documents = load_documents()
    chunks = chunk_documents(documents)

    print(f"Total documents: {len(documents)}")
    print(f"Total chunks: {len(chunks)}")

    for chunk in chunks[:5]:
        print("\nChunk ID:", chunk["chunk_id"])
        print("Source:", chunk["source"])
        print("Text:", chunk["text"][:100])
