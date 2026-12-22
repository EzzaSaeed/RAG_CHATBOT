
import sys
from pathlib import Path

import numpy as np
import streamlit as st
from dotenv import load_dotenv

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR / "src"

sys.path.insert(0, str(SRC_DIR))

# Load environment variables
load_dotenv(BASE_DIR / ".env")

<<<<<<< HEAD
# Import existing RAG modules
=======
EMBEDDINGS_PATH = DATA_DIR / "embeddings.npy"


# --------------------------------------------------
# IMPORT MODULES
# --------------------------------------------------

>>>>>>> 738d0cb056b55d296ece8d7bcf8c76bbb191c77e
from loader import load_documents
from chunker import chunk_documents
from retriever import retrieve_chunks
from hybrid_retriever import create_bm25_index, hybrid_retrieve
from generator import generate_answer


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="MarketMind AI",
    page_icon="🧠",
    layout="wide"
)


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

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


# --------------------------------------------------
# LOAD KNOWLEDGE BASE
# --------------------------------------------------

@st.cache_resource
def load_knowledge_base():

    documents = load_documents()

    chunks = chunk_documents(documents)

<<<<<<< HEAD
    embeddings_path = BASE_DIR / "data" / "embeddings.npy"
    embeddings = np.load(embeddings_path)
=======
    embeddings = np.load(EMBEDDINGS_PATH)
>>>>>>> 738d0cb056b55d296ece8d7bcf8c76bbb191c77e

    if len(chunks) != len(embeddings):
        raise ValueError(
            "Chunks and embeddings do not match. "
            "Regenerate embeddings."
        )

    # Create BM25 keyword search index
    bm25 = create_bm25_index(chunks)

    return documents, chunks, embeddings, bm25


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.markdown("## 🧠 MarketMind AI")

    st.caption("Digital Marketing Knowledge Assistant")

    st.divider()

    st.markdown("### Navigation")

    st.write("💬 Chat Assistant")
    st.write("📚 Knowledge Base")
    st.write("🔍 Hybrid Search")
    st.write("📊 Project Statistics")

    st.divider()

    st.markdown("### About")

    st.write(
        "An AI-powered RAG assistant that answers "
        "questions using Digital Marketing documents "
        "with Hybrid Search."
    )

    if st.button("Clear Chat", use_container_width=True):

        st.session_state.messages = []

        st.rerun()


# --------------------------------------------------
# MAIN HEADING
# --------------------------------------------------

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


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

try:

    documents, chunks, embeddings, bm25 = load_knowledge_base()

except Exception as error:

    st.error(f"Could not load knowledge base: {error}")

    st.stop()


# --------------------------------------------------
# DASHBOARD STATISTICS
# --------------------------------------------------

st.markdown("## 📊 Project Statistics")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Documents", len(documents))

col2.metric("Total Chunks", len(chunks))

col3.metric("Retrieval Results", "Top 5")

col4.metric("Search Method", "Hybrid")

st.divider()


# --------------------------------------------------
# HYBRID SEARCH EXPLANATION
# --------------------------------------------------

st.markdown("## 🔍 Hybrid Search Architecture")

st.info(
    "MarketMind AI combines Vector Search and BM25 "
    "Keyword Search using Reciprocal Rank Fusion (RRF)."
)

col1, col2 = st.columns(2)

with col1:

    st.markdown("### 🧠 Vector Search")

    st.write(
        "Finds relevant information based on semantic "
        "meaning and contextual similarity."
    )

with col2:

    st.markdown("### 🔑 BM25 Keyword Search")

    st.write(
        "Finds relevant document chunks by matching "
        "important query keywords."
    )

st.markdown("### ⚙️ Reciprocal Rank Fusion (RRF)")

st.write(
    "RRF combines the rankings from Vector Search and BM25 "
    "to produce a final ranked list of relevant chunks."
)

st.code(
    "RRF Score = 1/(k + Vector Rank) + 1/(k + BM25 Rank)",
    language="text"
)

st.divider()


# --------------------------------------------------
# KNOWLEDGE BASE EXPLORER
# --------------------------------------------------

with st.expander("📚 Explore Knowledge Base"):

    for document in documents:

        st.write(f"📄 {document['source']}")


# --------------------------------------------------
# CHAT SECTION
# --------------------------------------------------

st.markdown("## 💬 Ask your question")

st.caption(
    "Ask anything about Digital Marketing. "
    "Answers are generated using your knowledge base."
)


# --------------------------------------------------
# INITIALIZE CHAT HISTORY
# --------------------------------------------------

if "messages" not in st.session_state:

    st.session_state.messages = []


# --------------------------------------------------
# DISPLAY PREVIOUS MESSAGES
# --------------------------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message.get("sources"):

            with st.expander("📚 View Retrieved Sources"):

                for source in message["sources"]:

                    st.markdown(f"**{source['source']}**")

                    st.caption(
                        f"Chunk ID: {source['chunk_id']} "
                        f"| RRF Score: {source['score']:.6f}"
                    )

                    st.write(source["text"])

        if message.get("comparison"):

            with st.expander("🔬 Compare Retrieval Methods"):

                st.markdown("**Vector Search Top 5**")

                for item in message["comparison"]["vector"]:

                    st.write(item["chunk_id"])

                st.divider()

                st.markdown("**Hybrid Search Top 5**")

                for item in message["comparison"]["hybrid"]:

                    st.write(
                        f"{item['chunk_id']} "
                        f"(RRF: {item['score']:.6f})"
                    )


# --------------------------------------------------
# CHAT INPUT
# --------------------------------------------------

question = st.chat_input(
    "Ask about SEO, email marketing, social media..."
)


# --------------------------------------------------
# PROCESS QUESTION
# --------------------------------------------------

if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):

        st.markdown(question)

    with st.chat_message("assistant"):

        with st.spinner(
            "Running Vector Search, BM25 and generating answer..."
        ):

            try:

                # ----------------------------------
                # 1. VECTOR SEARCH
                # ----------------------------------

                vector_results = retrieve_chunks(
                    question,
                    chunks,
                    embeddings,
                    top_k=5
                )

                # ----------------------------------
                # 2. HYBRID SEARCH
                # ----------------------------------

                retrieved = hybrid_retrieve(
                    question,
                    chunks,
                    embeddings,
                    bm25,
                    top_k=5
                )

                # ----------------------------------
                # 3. GENERATE ANSWER
                # ----------------------------------

                answer = generate_answer(
                    question,
                    retrieved
                )

                st.markdown(answer)

                # ----------------------------------
                # 4. DISPLAY HYBRID SOURCES
                # ----------------------------------

                if retrieved:

                    with st.expander(
                        "📚 View Retrieved Sources"
                    ):

                        for source in retrieved:

                            st.markdown(
                                f"**{source['source']}**"
                            )

                            st.caption(
                                f"Chunk ID: {source['chunk_id']} "
                                f"| RRF Score: {source['score']:.6f}"
                            )

                            st.write(source["text"])

                # ----------------------------------
                # 5. COMPARE SEARCH METHODS
                # ----------------------------------

                with st.expander(
                    "🔬 Compare Vector vs Hybrid Search"
                ):

                    tab1, tab2 = st.tabs([
                        "Vector Search",
                        "Hybrid Search"
                    ])

                    with tab1:

                        st.markdown(
                            "### Vector Search Results"
                        )

                        for index, item in enumerate(
                            vector_results, start=1
                        ):

                            st.write(
                                f"{index}. {item['chunk_id']}"
                            )

                            st.caption(
                                f"Source: {item['source']} "
                                f"| Similarity: {item['score']:.4f}"
                            )

                    with tab2:

                        st.markdown(
                            "### Hybrid Search Results"
                        )

                        for index, item in enumerate(
                            retrieved, start=1
                        ):

                            st.write(
                                f"{index}. {item['chunk_id']}"
                            )

                            st.caption(
                                f"Source: {item['source']} "
                                f"| RRF Score: {item['score']:.6f}"
                            )

                # ----------------------------------
                # 6. SAVE CHAT HISTORY
                # ----------------------------------

                st.session_state.messages.append({

                    "role": "assistant",

                    "content": answer,

                    "sources": retrieved,

                    "comparison": {
                        "vector": vector_results,
                        "hybrid": retrieved
                    }

                })

            except Exception as error:

                st.error(
                    f"An error occurred: {error}"
                )
