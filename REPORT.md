# RAG Retrieval Evaluation Report

## Project: MarketMind AI

### 1. Objective
The objective was to evaluate the retrieval performance of the RAG chatbot using 20 golden questions. We measured Recall@5 before and after implementing hybrid search.

### 2. Dataset
- Documents: 10
- Total chunks: 37
- Golden questions: 20
- Embedding model: all-MiniLM-L6-v2
- Evaluation metric: Recall@5

### 3. Baseline: Vector Search
The original system uses vector search with cosine similarity to retrieve the five most relevant chunks for each question.

**Average Recall@5: 100%**

### 4. Improved Method: Hybrid Search
Hybrid search combines vector search and BM25 keyword search. Reciprocal Rank Fusion (RRF) combines the rankings from both methods.

**Average Recall@5: 100%**

### 5. Results Comparison

| Method | Average Recall@5 |
|---|---:|
| Vector Search (Baseline) | 100% |
| Hybrid Search (Vector + BM25 + RRF) | 100% |

**Change: 0 percentage points**

### 6. Conclusion
Both retrieval methods successfully retrieved all expected relevant chunks within the top five results for all 20 golden questions.

Hybrid search maintained the same Recall@5 as the baseline. No improvement was observed because the original vector search already performed perfectly on this evaluation dataset.

This experiment demonstrates how combining semantic search with keyword-based search can be evaluated against an existing retrieval system. Further testing with more diverse and challenging questions would help identify differences between the two methods.
