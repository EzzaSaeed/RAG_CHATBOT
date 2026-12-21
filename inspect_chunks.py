
import sys
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

from loader import load_documents
from chunker import chunk_documents

documents = load_documents()
chunks = chunk_documents(documents)

print("Total documents:", len(documents))
print("Total chunks:", len(chunks))

for chunk in chunks:
    print("\n" + "=" * 70)
    print("ID:", chunk["chunk_id"])
    print("SOURCE:", chunk["source"])
    print("TEXT:", chunk["text"][:300].replace("\n", " "))
