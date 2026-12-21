import json
from pathlib import Path

file_path = Path("data/golden_dataset.json")

with file_path.open("r", encoding="utf-8") as file:
    dataset = json.load(file)

questions = dataset["questions"]

print("Total golden questions:", len(questions))

for item in questions:
    print(
        f"Q{item['id']}: {item['question']}"
        f" | Relevant chunks: {item['relevant_chunk_ids']}"
    )

assert len(questions) == 20
assert all(item["expected_answer"] for item in questions)
assert all(item["relevant_chunk_ids"] for item in questions)

print("\nGolden dataset validation successful!")