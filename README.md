# Digital Marketing RAG Assistant

A Retrieval-Augmented Generation (RAG) application that answers questions about Digital Marketing using a collection of local Markdown documents.

The system retrieves relevant document chunks and generates context-based answers using an LLM through OpenRouter.

## Features

- Loads 10 Digital Marketing documents.
- Splits documents into overlapping chunks with 150-character overlap.
- Generates embeddings using Sentence Transformers.
- Retrieves the top 5 relevant chunks using vector search and cosine similarity.
- Supports hybrid search by combining vector search and BM25 keyword search.
- Uses Reciprocal Rank Fusion (RRF) to combine retrieval rankings.
- Generates context-based answers using an LLM.
- Includes source file and chunk references in context.
- Refuses to answer unsupported questions.
- Supports interactive questions through the application.

## Technologies Used

- Python
- NumPy
- Sentence Transformers
- BM25 (rank-bm25)
- OpenAI Python SDK
- OpenRouter API
- python-dotenv
- Streamlit
- uv

## Project Structure

```text
rag-assignment-5/
│
├── data/
│   ├── embeddings.npy
│   └── golden_dataset.json
│
├── documents/
│   └── 10 Digital Marketing Markdown files
│
├── results/
│   ├── baseline_results.json
│   └── hybrid_results.json
│
├── src/
│   ├── loader.py
│   ├── chunker.py
│   ├── embedder.py
│   ├── retriever.py
│   ├── hybrid_retriever.py
│   └── generator.py
│
├── app.py
├── baseline_eval.py
├── hybrid_eval.py
├── check_golden.py
├── inspect_chunks.py
├── REPORT.md
├── examples.md
├── README.md
├── .gitignore
└── pyproject.toml
```

## Installation

Clone the repository:

```bash
git clone https://github.com/EzzaSaeed/RAG_CHATBOT.git
```

Navigate to the project:

```bash
cd RAG_CHATBOT
```

Install dependencies:

```bash
uv sync
```

## Environment Variables

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=your_openrouter_api_key
OPENAI_BASE_URL=https://openrouter.ai/api/v1
LLM_MODEL=your_openrouter_model_id
```

Keep your API key private. Do not upload your `.env` file to GitHub.

## Generate Embeddings

Run:

```bash
uv run python src/embedder.py
```

## Run the RAG Assistant

Run:

```bash
uv run streamlit run app.py
```

Open the local URL provided by Streamlit.

## Retrieval Evaluation

The project includes a retrieval evaluation setup using 20 golden questions.

Each question contains:
- An expected answer.
- One or more relevant chunk IDs.

The evaluation measures Recall@5 to check whether the expected relevant chunks appear in the top five retrieved results.

### Baseline: Vector Search

The original retrieval system uses vector embeddings and cosine similarity.

### Hybrid Search

The improved retrieval system combines:
- Vector Search for semantic similarity.
- BM25 for keyword-based matching.
- Reciprocal Rank Fusion (RRF) to combine both rankings.

### Evaluation Results

| Method | Recall@5 |
|---|---:|
| Vector Search (Baseline) | 100% |
| Hybrid Search (Vector + BM25 + RRF) | 100% |

Both methods successfully retrieved all expected relevant chunks for the 20 evaluation questions.

Hybrid search maintained the same Recall@5 as the baseline on this dataset.

See [REPORT.md](REPORT.md) for the detailed evaluation report.

## Example Questions

- What is digital marketing?
- What is SEO?
- What is the difference between SEO and SEM?
- What are the benefits of email marketing?
- What is the difference between email and content marketing?

For unsupported questions, the assistant responds:

> I don't know based on the available documents.

## Example Results

See [examples.md](https://github.com/EzzaSaeed/RAG_CHATBOT/blob/main/examples.md) for sample questions and expected results.

## How It Works

1. Documents are loaded from the documents folder.
2. Documents are divided into overlapping chunks.
3. Sentence Transformers generates vector embeddings.
4. The retriever finds relevant chunks using vector similarity.
5. BM25 performs keyword-based retrieval.
6. RRF combines the vector and BM25 rankings.
7. The LLM generates an answer using retrieved context.
8. The assistant provides source references and refuses unsupported questions.

## Live Demo

[Try the Digital Marketing RAG Assistant](https://ragchatbot-ojuub4oxkeqp8xmw5phvwx.streamlit.app/)

## Author

**Ezza Saeed**

GitHub: [EzzaSaeed](https://github.com/EzzaSaeed)
