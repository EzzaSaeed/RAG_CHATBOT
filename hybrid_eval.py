import sys
import json
import numpy as np
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

from loader import load_documents
from chunker import chunk_documents
from hybrid_retriever import create_bm25_index, hybrid_retrieve

# Load documents, chunks and embeddings
documents = load_documents()
chunks = chunk_documents(documents)
embeddings = np.load("data/embeddings.npy")

print("Total documents:", len(documents))
print("Total chunks:", len(chunks))
print("Embeddings shape:", embeddings.shape)

if len(chunks) != len(embeddings):
    raise ValueError("Chunks and embeddings do not match!")

# Create BM25 index
bm25 = create_bm25_index(chunks)

# Load golden dataset
with open("data/golden_dataset.json", "r", encoding="utf-8") as file:
    dataset = json.load(file)

available_ids = {chunk["chunk_id"] for chunk in chunks}
results = []

# Evaluate every question
for item in dataset["questions"]:
    question = item["question"]
    relevant_ids = set(item["relevant_chunk_ids"])

    missing_ids = relevant_ids - available_ids
    if missing_ids:
        raise ValueError(f"Unknown chunk IDs: {missing_ids}")

    retrieved = hybrid_retrieve(
        question,
        chunks,
        embeddings,
        bm25,
        top_k=5
    )

    retrieved_ids = {chunk["chunk_id"] for chunk in retrieved}
    found = relevant_ids.intersection(retrieved_ids)

    recall = len(found) / len(relevant_ids)

    results.append({
        "id": item["id"],
        "question": question,
        "relevant_chunk_ids": list(relevant_ids),
        "retrieved_chunk_ids": [
            chunk["chunk_id"] for chunk in retrieved
        ],
        "relevant_chunks_found": len(found),
        "total_relevant_chunks": len(relevant_ids),
        "recall_at_5": recall
    })

    print(
        f"Q{item['id']}: Recall@5 = "
        f"{recall:.2f} ({len(found)}/{len(relevant_ids)})"
    )

# Calculate average Recall@5
average_recall = sum(
    result["recall_at_5"] for result in results
) / len(results)

print("\n==============================")
print("HYBRID SEARCH EVALUATION")
print("==============================")
print("Total questions:", len(results))
print(f"Average Recall@5: {average_recall:.4f}")
print(f"Average Recall@5 (%): {average_recall * 100:.2f}%")

# Save results
output_folder = Path("results")
output_folder.mkdir(exist_ok=True)

with open(
    output_folder / "hybrid_results.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(
        {
            "method": "Vector Search + BM25 + RRF",
            "average_recall_at_5": average_recall,
            "results": results
        },
        file,
        indent=4
    )

print("\nResults saved in results/hybrid_results.json")
