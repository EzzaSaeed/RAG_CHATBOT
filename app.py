
import os
import sys
import numpy as np
import streamlit as st

from pathlib import Path
from dotenv import load_dotenv

# Project paths
BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR / "src"
DATA_DIR = BASE_DIR / "data"

sys.path.insert(0, str(SRC_DIR))

load_dotenv(BASE_DIR / ".env")

EMBEDDINGS_PATH = DATA_DIR / "embeddings.npy"

# Import RAG modules
from loader import load_documents
from chunker import chunk_documents
from hybrid_retriever import create_bm25_index, hybrid_retrieve
from generator import generate_answer


# Page configuration
st.set_page_config(
    page_title="MarketMind AI",
    page_icon="🧠",
    layout="wide"
)


# Custom styling
st.markdown("""
<style>
.stApp {
    background-color: #0E1726;
    color: #F1F5F9;
}

.main-title {
    font-size: 36px;
    font-weight: bold;
    color: #5EEAD4;
}

.subtitle {
    color: #94A3B8;
    font-size: 16px;
}

div[data-testid="stMetric"] {
    background: #1E293B;
    padding: 15px;
    border-radius: 12px;
}

div[data-testid="stChatMessage"] {
    background-color: #1E293B;
    border-radius: 12px;
    padding: 12px;
}
</style>
""", unsafe_allow_html=True)


# Load knowledge base once
@st.cache_resource
def load_knowledge_base():

    documents = load_documents()
    chunks = chunk_documents(documents)

    embeddings = np.load(EMBEDDINGS_PATH)

    if len(chunks) != len(embeddings):
        raise ValueError(
            "Chunks and embeddings do not match. "
            "Regenerate embeddings."
        )

    # Create BM25 keyword search index
    bm25 = create_bm25_index(chunks)

    return documents, chunks, embeddings, bm25


# Sidebar
with st.sidebar:

    st.markdown("## 🧠 MarketMind AI")
    st.caption("Digital Marketing Knowledge Assistant")

    st.divider()

    st.markdown("### Navigation")
    st.write("💬 Chat Assistant")
    st.write("📚 Knowledge Base")
    st.write("📊 Project Statistics")

    st.divider()

    st.markdown("### About")
    st.write(
        "An AI-powered RAG assistant that answers "
        "questions using your Digital Marketing documents."
    )

    if st.button("Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# Main heading
st.markdown(
    '<div class="main-title">MarketMind AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Your intelligent Digital Marketing knowledge assistant.'
    '</div>',
    unsafe_allow_html=True
)

st.write("")


# Load documents and embeddings
try:

    documents, chunks, embeddings, bm25 = load_knowledge_base()

except Exception as error:

    st.error(f"Could not load knowledge base: {error}")
    st.stop()


# Dashboard statistics
col1, col2, col3 = st.columns(3)

col1.metric("Documents", len(documents))
col2.metric("Total Chunks", len(chunks))
col3.metric("Retrieval Results", "Top 5")

st.divider()


# Knowledge base explorer
with st.expander("📚 Explore Knowledge Base"):

    for document in documents:
        st.write(f"📄 {document['source']}")


# Chat section
st.markdown("## 💬 Ask your question")

st.caption(
    "Ask anything about Digital Marketing. "
    "Answers are generated using your knowledge base."
)


# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []


# Display previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message.get("sources"):

            with st.expander("📚 View Sources"):

                for source in message["sources"]:

                    st.markdown(f"**{source['source']}**")

                    st.caption(
                        f"Chunk ID: {source['chunk_id']} "
                        f"| RRF Score: {source['score']:.4f}"
                    )

                    st.write(source["text"])


# Chat input
question = st.chat_input(
    "Ask about SEO, email marketing, social media..."
)


# Process user question
if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        with st.spinner("Searching documents and generating answer..."):

            try:

                # Hybrid retrieval: Vector + BM25 + RRF
                retrieved = hybrid_retrieve(
                    question,
                    chunks,
                    embeddings,
                    bm25,
                    top_k=5
                )

                # Generate answer using retrieved chunks
                answer = generate_answer(
                    question,
                    retrieved
                )

                st.markdown(answer)

                # Display retrieved sources
                if retrieved:

                    with st.expander("📚 View Retrieved Sources"):

                        for source in retrieved:

                            st.markdown(f"**{source['source']}**")

                            st.caption(
                                f"Chunk ID: {source['chunk_id']} "
                                f"| RRF Score: {source['score']:.4f}"
                            )

                            st.write(source["text"])

                # Save assistant response
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": retrieved
                })

            except Exception as error:

                st.error(f"An error occurred: {error}")

