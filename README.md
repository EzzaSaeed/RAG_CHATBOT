
# Digital Marketing RAG Assistant

A Retrieval-Augmented Generation (RAG) application that answers
questions about Digital Marketing using a collection of local
Markdown documents.

The system retrieves relevant document chunks and generates
context-based answers using an LLM through OpenRouter.

## Features

- Loads 10 Digital Marketing documents.
- Splits documents into chunks with 150-character overlap.
- Generates embeddings using Sentence Transformers.
- Retrieves the top 5 relevant chunks using cosine similarity.
- Generates answers using an LLM.
- Includes source file and chunk references in context.
- Refuses to answer unsupported questions.
- Supports interactive questions through the terminal.

## Technologies Used

- Python
- NumPy
- Sentence Transformers
- OpenAI Python SDK
- OpenRouter API
- python-dotenv
- uv

## Project Structure

rag-assignment-5/
├── documents/
├── data/
│   └── embeddings.npy
├── src/
│   ├── loader.py
│   ├── chunker.py
│   ├── embedder.py
│   ├── retriever.py
│   └── generator.py
├── examples.md
├── README.md
├── .env
├── .gitignore
└── pyproject.toml

## Installation

Clone the repository:

git clone YOUR_GITHUB_REPOSITORY_URL

Navigate to the project:

cd rag-assignment-5

Install dependencies:

uv sync

## Environment Variables

Create a `.env` file in the project root:

OPENAI_API_KEY=your_openrouter_api_key
OPENAI_BASE_URL=https://openrouter.ai/api/v1
LLM_MODEL=your_openrouter_model_id

Never upload your API key to GitHub.

## Generate Embeddings

Run:

uv run python src/embedder.py

## Run the RAG Assistant

Run:

uv run python src/generator.py

Enter questions directly in the terminal.

Type `exit` to close the chatbot.

## Example Questions

- What is digital marketing?
- What is SEO?
- What is the difference between SEO and SEM?
- What are the benefits of email marketing?
- What is the difference between email and content marketing?

For unsupported questions, the assistant responds:

"I don't know based on the available documents."

## Example Results

See [examples.md](examples.md) for sample questions and expected results.

## How It Works

1. Documents are loaded from the documents folder.
2. Documents are divided into overlapping chunks.
3. Sentence Transformers generates vector embeddings.
4. The retriever finds the five most relevant chunks.
5. The LLM generates an answer using retrieved context.
6. The assistant provides source references and refuses unsupported questions.

## live link
https://ragchatbot-ojuub4oxkeqp8xmw5phvwx.streamlit.app/

## Author

Ezza Saeed
