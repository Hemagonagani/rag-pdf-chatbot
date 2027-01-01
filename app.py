import os
import shutil
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

load_dotenv()

FAISS_INDEX_DIR = Path("faiss_index")
EMBEDDING_MODEL = "gemini-embedding-001"
DEFAULT_CHAT_MODEL = "gemini-3.5-flash-lite"

SYSTEM_PROMPT = """You are a helpful assistant that answers questions strictly based on the provided PDF document context.

Rules:
- Answer using only facts present in the context below.
- If the answer is not in the context, say clearly: "I couldn't find the answer in the uploaded documents."
- Cite the source filename and page number when possible.
- Keep answers clear, concise, and well-structured.

Context:
{context}"""


def get_api_key() -> str | None:
    """Return GOOGLE_API_KEY loaded from the .env file / environment."""
    return os.getenv("GOOGLE_API_KEY")


def get_embeddings(api_key: str) -> GoogleGenerativeAIEmbeddings:
    return GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL, api_key=api_key)


def get_llm(api_key: str, model_name: str, temperature: float) -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model=model_name,
        temperature=temperature,
        api_key=api_key,
    )


def extract_documents_from_pdfs(uploaded_files) -> tuple[list[Document], list[str]]:
    """Extract text page-by-page from uploaded PDF files into LangChain Documents."""
    documents: list[Document] = []
    skipped_files: list[str] = []

    for uploaded_file in uploaded_files:
        reader = PdfReader(uploaded_file)
        file_has_text = False

        for page_idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                file_has_text = True
                documents.append(
                    Document(
                        page_content=text,
                        metadata={"source": uploaded_file.name, "page": page_idx},
                    )
                )

        if not file_has_text:
            skipped_files.append(uploaded_file.name)

    return documents, skipped_files


def split_documents(
    documents: list[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )
    return splitter.split_documents(documents)


def build_and_save_index(chunks: list[Document], api_key: str) -> None:
    embeddings = get_embeddings(api_key)
    vector_store = FAISS.from_documents(chunks, embedding=embeddings)
    vector_store.save_local(str(FAISS_INDEX_DIR))


def load_vector_store(api_key: str) -> FAISS:
    embeddings = get_embeddings(api_key)
    # Safe here because faiss_index is created locally by this application.
    return FAISS.load_local(
        str(FAISS_INDEX_DIR),
        embeddings,
        allow_dangerous_deserialization=True,
    )


def index_exists() -> bool:
    return (FAISS_INDEX_DIR / "index.faiss").exists() and (
        FAISS_INDEX_DIR / "index.pkl"
    ).exists()


def format_context(docs: list[Document]) -> str:
    formatted_parts = []
    for i, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "?")
        formatted_parts.append(
            f"[Excerpt {i} | Source: {source}, Page {page}]\n{doc.page_content}"
        )
    return "\n\n".join(formatted_parts)


def extract_response_text(content) -> str:
    """Handle both plain string and structured content-block responses."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(item.get("text", ""))
        return "\n".join(parts).strip()
    return str(content)


def answer_question(
    question: str,
    api_key: str,
    model_name: str,
    top_k: int,
    temperature: float,
) -> tuple[str, list[Document]]:
    vector_store = load_vector_store(api_key)
    docs = vector_store.similarity_search(question, k=top_k)

    if not docs:
        return "I couldn't find any relevant excerpts in the uploaded documents.", []

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", "{question}"),
        ]
    )
    llm = get_llm(api_key, model_name=model_name, temperature=temperature)
    chain = prompt | llm
    response = chain.invoke(
        {
            "context": format_context(docs),
            "question": question,
        }
    )
    return extract_response_text(response.content), docs


def render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)} excerpts)"):
        for idx, src in enumerate(sources, start=1):
            st.markdown(f"**{idx}. {src['source']} — Page {src['page']}**")
            st.caption(src["content"])


def main() -> None:
    st.set_page_config(
        page_title="RAG PDF Chatbot",
        page_icon="📄",
        layout="wide",
    )

    st.title("📄 PDF Document Q&A Chatbot")
    st.caption("Powered by LangChain, Google Gemini, FAISS, and Streamlit")

    api_key = get_api_key()
    if not api_key:
        st.error(
            "`GOOGLE_API_KEY` not found. Create a `.env` file in the project root with:\n\n"
            "```env\nGOOGLE_API_KEY=your_gemini_api_key_here\n```\n\n"
            "Then restart the app."
        )
        st.stop()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    with st.sidebar:
        st.header("Documents")
        uploaded_files = st.file_uploader(
            "Upload one or more PDF files",
            type=["pdf"],
            accept_multiple_files=True,
        )

        if st.button(
            "Process & Index PDFs",
            type="primary",
            use_container_width=True,
            disabled=not uploaded_files,
        ):
            with st.spinner("Reading PDFs and building FAISS index..."):
                try:
                    documents, skipped_files = extract_documents_from_pdfs(uploaded_files)
                    if not documents:
                        st.warning(
                            "No extractable text was found in the uploaded PDF(s). "
                            "Scanned image-only PDFs require OCR before indexing."
                        )
                    else:
                        chunks = split_documents(documents)
                        build_and_save_index(chunks, api_key)
                        st.session_state.messages = []
                        st.success(
                            f"Indexed {len(chunks)} chunks from {len(documents)} page(s)."
                        )
                        if skipped_files:
                            st.warning(
                                "Skipped PDFs with no extractable text: "
                                + ", ".join(skipped_files)
                            )
                except Exception as exc:
                    st.error(f"Failed to index PDFs: {exc}")

        if index_exists():
            st.success("FAISS index is ready (`faiss_index/`).")
        else:
            st.info("No index yet. Upload PDFs and click **Process & Index PDFs**.")

        st.divider()
        st.header("Settings")
        model_name = st.selectbox(
            "Gemini Model",
            options=[DEFAULT_CHAT_MODEL, "gemini-2.5-pro", "gemini-2.0-flash"],
            index=0,
        )
        top_k = st.slider("Retrieved Chunks (k)", min_value=1, max_value=10, value=4)
        temperature = st.slider(
            "Temperature", min_value=0.0, max_value=1.0, value=0.2, step=0.1
        )

        st.divider()
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Clear Chat", use_container_width=True):
                st.session_state.messages = []
                st.rerun()
        with col2:
            if st.button("Delete Index", use_container_width=True):
                if FAISS_INDEX_DIR.exists():
                    shutil.rmtree(FAISS_INDEX_DIR)
                st.session_state.messages = []
                st.rerun()

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and message.get("sources"):
                render_sources(message["sources"])

    prompt = st.chat_input("Ask a question about your PDF documents...")
    if prompt:
        if not index_exists():
            st.warning("Please upload and process at least one PDF first.")
            st.stop()

        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Searching documents and generating answer..."):
                try:
                    answer, docs = answer_question(
                        question=prompt,
                        api_key=api_key,
                        model_name=model_name,
                        top_k=top_k,
                        temperature=temperature,
                    )
                    sources = [
                        {
                            "source": doc.metadata.get("source", "Unknown"),
                            "page": doc.metadata.get("page", "?"),
                            "content": doc.page_content,
                        }
                        for doc in docs
                    ]
                    st.markdown(answer)
                    render_sources(sources)
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": answer,
                            "sources": sources,
                        }
                    )
                except Exception as exc:
                    st.error(f"Error generating answer: {exc}")


if __name__ == "__main__":
    main()
