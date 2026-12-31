import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from backend import build_self_rag_graph, create_initial_state


# ============================================================
# App configuration and styling
# ============================================================
load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")

st.set_page_config(
    page_title="NexaAI | Self-RAG Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1150px;
    }
    .hero {
        padding: 1.5rem 1.7rem;
        border-radius: 18px;
        margin-bottom: 1.2rem;
        background: linear-gradient(120deg, #172554 0%, #1e3a8a 55%, #4338ca 100%);
        color: white;
    }
    .hero h1 {
        color: white;
        margin: 0 0 .35rem 0;
        font-size: 2rem;
    }
    .hero p {
        color: #dbeafe;
        margin: 0;
        font-size: 1rem;
    }
    div[data-testid="stMetric"] {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        padding: 12px;
        border-radius: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <h1>🤖 NexaAI Self-RAG Assistant</h1>
      <p>Ask questions about company policies, company information, products and pricing.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# Cached backend initialization
# ============================================================
DATA_DIR = Path(__file__).resolve().parent / "data"

@st.cache_resource(show_spinner="Loading company documents and building the search index...")
def get_self_rag_app(data_dir: str):
    return build_self_rag_graph(documents_dir=data_dir)


if not os.getenv("GROQ_API_KEY"):
    st.error("GROQ_API_KEY was not found. Add it to your .env file.")
    st.stop()

try:
    graph_app, total_pages, total_chunks = get_self_rag_app(str(DATA_DIR))
except Exception as error:
    st.error(f"Could not initialize the Self-RAG backend: {error}")
    st.info(
        f"Expected PDFs in: {DATA_DIR}. Check the folder and exact filenames: Company_Policies.pdf, Company_Profile.pdf, Product_and_Pricing.pdf."
    )
    st.stop()


# ============================================================
# Session state
# ============================================================
if "messages" not in st.session_state:
    st.session_state.messages = []


# ============================================================
# Sidebar
# ============================================================
with st.sidebar:
    st.header("⚙️ Assistant settings")
    st.caption("Self-RAG pipeline")
    st.markdown("---")

    st.markdown("**Knowledge base**")
    st.metric("PDF pages loaded", total_pages)
    st.metric("Text chunks indexed", total_chunks)

    st.markdown("---")
    st.markdown("**Evaluation stages**")
    st.markdown(
        """
        1. Retrieval decision
        2. Document relevance grading
        3. Answer generation
        4. IsSUP — grounding check
        5. IsUSE — usefulness check
        6. Query rewriting when needed
        """
    )

    st.markdown("---")
    st.markdown("**🧰 Technologies used**")
    st.markdown(
        """
        - **Frontend:** Streamlit
        - **LLM:** Groq (ChatGroq)
        - **Embeddings:** Ollama (nomic-embed-text)
        - **Orchestration:** LangChain, LangGraph
        - **Vector search:** FAISS
        - **PDF processing:** PyPDF, PyPDFLoader
        - **Text splitting:** RecursiveCharacterTextSplitter
        - **Configuration:** Python, python-dotenv
        """
    )

    st.markdown("---")
    if st.button("🧹 Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.caption("Powered by LangGraph · LangChain · FAISS · Groq · Ollama")


# ============================================================
# Render previous conversation
# ============================================================
def show_execution_details(details: dict):
    with st.expander("🔎 View Self-RAG execution details"):
        col1, col2, col3 = st.columns(3)
        col1.metric("Retrieved chunks", details.get("retrieved", 0))
        col2.metric("Relevant chunks", details.get("relevant", 0))
        col3.metric("Query rewrites", details.get("rewrite_tries", 0))

        st.write("**Retrieval required:**", details.get("need_retrieval", "N/A"))
        st.write("**IsSUP:**", details.get("issup", "Not applicable"))
        st.write("**IsUSE:**", details.get("isuse", "Not applicable"))

        if details.get("use_reason"):
            st.write("**Usefulness reason:**", details["use_reason"])

        if details.get("evidence"):
            st.write("**Supporting evidence:**")
            for quote in details["evidence"]:
                st.markdown(f"- “{quote}”")

        if details.get("sources"):
            st.write("**Retrieved sources:**")
            for source in details["sources"]:
                st.markdown(f"- {source}")


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and message.get("details"):
            show_execution_details(message["details"])


# ============================================================
# Chat input and backend invocation
# ============================================================
question = st.chat_input(
    "Ask about company policies, products, pricing or NexaAI..."
)

if question:
    st.session_state.messages.append(
        {"role": "user", "content": question}
    )

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking, retrieving and checking the answer..."):
            try:
                result = graph_app.invoke(
                    create_initial_state(question),
                    config={"recursion_limit": 80},
                )

                answer = result.get(
                    "answer",
                    "I couldn't generate an answer.",
                )

                sources = []
                for doc in result.get("relevant_docs", []) or []:
                    metadata = doc.metadata or {}
                    source = metadata.get("source", "Company document")
                    page = metadata.get("page")

                    source_label = Path(source).name
                    if page is not None:
                        source_label += f" — page {page + 1}"

                    if source_label not in sources:
                        sources.append(source_label)

                details = {
                    "need_retrieval": result.get("need_retrieval", False),
                    "retrieved": len(result.get("docs", []) or []),
                    "relevant": len(result.get("relevant_docs", []) or []),
                    "rewrite_tries": result.get("rewrite_tries", 0),
                    "issup": result.get("issup", "Not applicable"),
                    "isuse": result.get("isuse", "Not applicable"),
                    "use_reason": result.get("use_reason", ""),
                    "evidence": result.get("evidence", []) or [],
                    "sources": sources,
                }

                st.markdown(answer)
                show_execution_details(details)

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "details": details,
                    }
                )

            except Exception as error:
                error_message = f"An error occurred while processing your question: {error}"
                st.error(error_message)
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": error_message,
                    }
                )
