
from chunker import chunk_documents


def test_chunk_documents():

    documents = [
        {
            "source": "test.md",
            "text": "Digital marketing is the promotion of products and services online. " * 30
        }
    ]

    chunks = chunk_documents(documents)

    # Chunks should be generated
    assert len(chunks) > 1

    # Every chunk should have required fields
    for chunk in chunks:
        assert "chunk_id" in chunk
        assert "source" in chunk
        assert "text" in chunk

        assert chunk["source"] == "test.md"
        assert chunk["text"].strip() != ""
