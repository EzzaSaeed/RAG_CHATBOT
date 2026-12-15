
import os

from dotenv import load_dotenv
from openai import OpenAI


load_dotenv()


def generate_answer(question, retrieved_chunks):

    """
    Generate an answer using only retrieved context.
    """

    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL")
    model_name = os.getenv("LLM_MODEL")

    if not api_key or not model_name:
        raise ValueError(
            "API key or model name is missing in .env"
        )

    if not retrieved_chunks:
        return "I don't know based on the available documents."

    client = OpenAI(
        api_key=api_key,
        base_url=base_url or None
    )

    context = "\n\n".join(
        f"Source: {chunk['source']}\n"
        f"Chunk ID: {chunk['chunk_id']}\n"
        f"Content: {chunk['text']}"
        for chunk in retrieved_chunks
    )

    prompt = f"""
You are a Digital Marketing Knowledge Assistant.

Answer the user's question using ONLY the
provided context.

Rules:
1. Do not invent facts.
2. Do not use outside knowledge.
3. If the context does not contain the answer,
   say: I don't know based on the available documents.
4. Give clear and simple explanations.
5. Mention the source files used.

Context:
{context}

User Question:
{question}

Answer:
"""

    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {
                "role": "system",
                "content": "You are a helpful RAG assistant."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0
    )

    return response.choices[0].message.content



if __name__ == "__main__":

    from loader import load_documents
    from chunker import chunk_documents
    from retriever import retrieve_chunks
    import numpy as np

    # Load documents and embeddings only once
    documents = load_documents()
    chunks = chunk_documents(documents)
    embeddings = np.load("data/embeddings.npy")

    print("\nDigital Marketing RAG Assistant")
    print("Type 'exit' to close the chatbot.")

    while True:

        question = input("\nAsk your question: ").strip()

        if question.lower() in ["exit", "quit"]:
            print("\nChatbot closed. Goodbye!")
            break

        if not question:
            print("Please enter a question.")
            continue

        retrieved = retrieve_chunks(
            question,
            chunks,
            embeddings,
            top_k=5
        )

        answer = generate_answer(question, retrieved)

        print("\nGenerated Answer:")
        print(answer)
