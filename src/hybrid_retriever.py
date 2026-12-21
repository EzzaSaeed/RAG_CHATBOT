import re
from rank_bm25 import BM25Okapi
from retriever import retrieve_chunks


def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())


def create_bm25_index(chunks):
    tokenized_chunks = [
        tokenize(chunk["text"]) for chunk in chunks
    ]
    return BM25Okapi(tokenized_chunks)


def hybrid_retrieve(
    query,
    chunks,
    embeddings,
    bm25,
    top_k=5,
    rrf_k=60
):
    # Get complete vector search ranking
    vector_results = retrieve_chunks(
        query, chunks, embeddings, top_k=len(chunks)
    )

    # Get BM25 ranking
    query_tokens = tokenize(query)
    bm25_scores = bm25.get_scores(query_tokens)

    bm25_indices = sorted(
        range(len(chunks)),
        key=lambda i: bm25_scores[i],
        reverse=True
    )

    # Reciprocal Rank Fusion
    rrf_scores = {}

    for rank, result in enumerate(vector_results, start=1):
        chunk_id = result["chunk_id"]
        rrf_scores[chunk_id] = (
            rrf_scores.get(chunk_id, 0) + 1 / (rrf_k + rank)
        )

    for rank, index in enumerate(bm25_indices, start=1):
        chunk_id = chunks[index]["chunk_id"]
        rrf_scores[chunk_id] = (
            rrf_scores.get(chunk_id, 0) + 1 / (rrf_k + rank)
        )

    # Sort combined rankings
    ranked_ids = sorted(
        rrf_scores,
        key=lambda chunk_id: (-rrf_scores[chunk_id], chunk_id)
    )

    chunk_lookup = {
        chunk["chunk_id"]: chunk for chunk in chunks
    }

    results = []

    for chunk_id in ranked_ids[:top_k]:
        result = chunk_lookup[chunk_id].copy()
        result["score"] = rrf_scores[chunk_id]
        results.append(result)

    return results
