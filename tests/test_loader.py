
from loader import load_documents


def test_load_documents():

    documents = load_documents()

    # At least 10 documents should load
    assert len(documents) >= 10

    # Every document should contain source and text
    for document in documents:
        assert "source" in document
        assert "text" in document
        assert document["text"].strip() != ""
