
import numpy as np
from retriever import retrieve_chunks


def test_retrieve_top_chunks():

    chunks = [
        {
            "chunk_id": 0,
            "source": "seo.md",
            "text": "SEO improves organic search visibility."
        },
        {
            "chunk_id": 1,
            "source": "email.md",
            "text": "Email marketing uses email communication."
        },
        {
            "chunk_id": 2,
            "source": "social.md",
            "text": "Social media marketing uses social platforms."
        }
    ]

    # Three normalized example embeddings
    embeddings = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0]
    ])

    # Mock query embedding to avoid loading a real model
    from unittest.mock import patch

    with patch(
        "retriever.get_embedding",
        return_value=np.array([1.0, 0.0, 0.0])
    ):
        results = retrieve_chunks(
            "What is SEO?",
            chunks,
            embeddings,
            top_k=2
        )

    assert len(results) == 2
    assert results[0]["source"] == "seo.md"
