
from pathlib import Path


def load_documents(folder_path="documents"):
    """
    Load all Markdown documents from a folder.

    Returns:
        A list of dictionaries containing
        the document source and its text.
    """

    documents_folder = Path(folder_path)

    if not documents_folder.exists():
        raise FileNotFoundError(
            f"Documents folder not found: {documents_folder}"
        )

    documents = []

    for file_path in sorted(documents_folder.glob("*.md")):

        text = file_path.read_text(encoding="utf-8").strip()

        if not text:
            print(f"Skipping empty file: {file_path.name}")
            continue

        document = {
            "source": file_path.name,
            "text": text
        }

        documents.append(document)

    return documents


if __name__ == "__main__":
    docs = load_documents()

    print(f"Total documents loaded: {len(docs)}")

    for doc in docs:
        print(f"\nSource: {doc['source']}")
        print(f"Content preview: {doc['text'][:100]}")
