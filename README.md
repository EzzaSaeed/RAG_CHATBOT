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

The original retrieval system uses vector embeddings
