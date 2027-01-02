import io
import os
import pickle
import re
import shutil
import urllib.request
from pathlib import Path

import streamlit as st
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from gtts import gTTS
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from rank_bm25 import BM25Okapi
from youtube_transcript_api import YouTubeTranscriptApi

load_dotenv()

FAISS_INDEX_DIR = Path("faiss_index")
CHUNKS_PKL_PATH = FAISS_INDEX_DIR / "chunks.pkl"
EMBEDDING_MODEL = "gemini-embedding-001"
DEFAULT_CHAT_MODEL = "gemini-3.5-flash-lite"

LANGUAGE_MAP = {
    "English": "en",
    "Telugu": "te",
    "Hindi": "hi",
}

SYSTEM_PROMPT = """You are a helpful assistant that answers questions strictly based on the provided document context.

Rules:
- Answer using only facts present in the context below.
- Use the chat history to understand follow-up questions.
- If the answer is not in the context, say clearly that you couldn't find the answer in the uploaded documents.
- Cite the source filename/URL and page/section number when possible.
- Respond in {language}.
- Keep answers clear, concise, and well-structured.

Context:
{context}"""

SUMMARY_PROMPT = """You are a helpful assistant. Summarize the following document excerpts into 5 to 7 clear, concise bullet points highlighting the key facts, skills, metrics, or main takeaways. Do not add any outside information. Respond in {language}.

Document Excerpts:
{context}"""

QUIZ_PROMPT = """You are an expert educator. Based ONLY on the following document excerpts, generate 5 multiple-choice questions (MCQs) with 4 options each (A, B, C, D). At the end of each question, clearly provide the **Correct Answer** and a brief 1-sentence explanation. Respond in {language}.

Document Excerpts:
{context}"""

COMPARE_PROMPT = """You are a helpful analyst. Compare the content across the different sources provided below. Highlight key similarities, differences, strengths, or notable variations in a clear Markdown table followed by 2-3 key takeaways. Do not add outside information. Respond in {language}.

Document Excerpts:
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


def extract_youtube_video_id(url: str) -> str | None:
    patterns = [
        r"(?:v=|\/)([0-9A-Za-z_-]{11}).*",
        r"youtu\.be\/([0-9A-Za-z_-]{11})",
    ]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    return None


def extract_documents_from_url(url: str) -> tuple[list[Document], str | None]:
    """Extract text from a Web URL or YouTube video transcript."""
    url = url.strip()
    if not url:
        return [], None

    video_id = extract_youtube_video_id(url)
    if video_id:
        try:
            transcript_list = YouTubeTranscriptApi.get_transcript(video_id)
            text = " ".join(entry["text"] for entry in transcript_list).strip()
            if text:
                return [
                    Document(
                        page_content=text,
                        metadata={"source": f"YouTube ({video_id})", "page": 1},
                    )
                ], None
            return [], f"No transcript available for YouTube video: {video_id}"
        except Exception as exc:
            return [], f"Could not fetch YouTube transcript: {exc}"

    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=10) as response:
            html = response.read().decode("utf-8", errors="replace")
        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()
        text = " ".join(soup.get_text(separator=" ").split())
        if text:
            return [
                Document(
                    page_content=text,
                    metadata={"source": url, "page": 1},
                )
            ], None
        return [], f"No readable text found at URL: {url}"
    except Exception as exc:
        return [], f"Could not fetch URL: {exc}"


def extract_documents_from_files(uploaded_files) -> tuple[list[Document], list[str]]:
    """Extract text from uploaded PDF, TXT, and CSV files into LangChain Documents."""
    documents: list[Document] = []
    skipped_files: list[str] = []

    for uploaded_file in uploaded_files:
        filename = uploaded_file.name
        ext = Path(filename).suffix.lower()

        if ext == ".pdf":
            reader = PdfReader(uploaded_file)
            file_has_text = False
            for page_idx, page in enumerate(reader.pages, start=1):
                text = (page.extract_text() or "").strip()
                if text:
                    file_has_text = True
                    documents.append(
                        Document(
                            page_content=text,
                            metadata={"source": filename, "page": page_idx},
                        )
                    )
            if not file_has_text:
                skipped_files.append(filename)

        elif ext in {".txt", ".csv"}:
            raw_bytes = uploaded_file.read()
            text = raw_bytes.decode("utf-8", errors="replace").strip()
            if text:
                documents.append(
                    Document(
                        page_content=text,
                        metadata={"source": filename, "page": 1},
                    )
                )
            else:
                skipped_files.append(filename)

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
    with open(CHUNKS_PKL_PATH, "wb") as f:
        pickle.dump(chunks, f)


def load_vector_store(api_key: str) -> FAISS:
    embeddings = get_embeddings(api_key)
    return FAISS.load_local(
        str(FAISS_INDEX_DIR),
        embeddings,
        allow_dangerous_deserialization=True,
    )


def load_saved_chunks() -> list[Document]:
    if CHUNKS_PKL_PATH.exists():
        with open(CHUNKS_PKL_PATH, "rb") as f:
            return pickle.load(f)
    return []


def index_exists() -> bool:
    return (FAISS_INDEX_DIR / "index.faiss").exists() and (
        FAISS_INDEX_DIR / "index.pkl"
    ).exists()


def hybrid_search(query: str, api_key: str, top_k: int) -> list[Document]:
    """Combine FAISS semantic search with BM25 keyword search."""
    vector_store = load_vector_store(api_key)
    faiss_docs = vector_store.similarity_search(query, k=top_k)

    chunks = load_saved_chunks()
    if not chunks:
        return faiss_docs

    tokenized_corpus = [doc.page_content.lower().split() for doc in chunks]
    bm25 = BM25Okapi(tokenized_corpus)
    tokenized_query = query.lower().split()
    scores = bm25.get_scores(tokenized_query)
    top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
    bm25_docs = [chunks[i] for i in top_indices if scores[i] > 0]

    # Deduplicate while preserving order (FAISS + BM25)
    seen = set()
    combined: list[Document] = []
    for doc in faiss_docs + bm25_docs:
        key = (doc.metadata.get("source"), doc.metadata.get("page"), doc.page_content[:120])
        if key not in seen:
            seen.add(key)
            combined.append(doc)
        if len(combined) >= top_k:
            break
    return combined


def transcribe_audio_with_gemini(audio_bytes: bytes, api_key: str, model_name: str) -> str:
    """Use Google Gemini to transcribe voice input into text."""
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=model_name,
        contents=[
            "Transcribe this audio accurately into text. Return only the transcribed question or text without any extra commentary.",
            types.Part.from_bytes(data=audio_bytes, mime_type="audio/wav"),
        ],
    )
    return (response.text or "").strip()


def text_to_speech_bytes(text: str, lang_code: str = "en") -> bytes | None:
    """Convert text response to MP3 audio bytes using gTTS."""
    try:
        clean_text = re.sub(r"[*#`]+", "", text).strip()
        if not clean_text:
            return None
        tts = gTTS(text=clean_text, lang=lang_code)
        fp = io.BytesIO()
        tts.write_to_fp(fp)
        fp.seek(0)
        return fp.read()
    except Exception:
        return None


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


def build_chat_history(messages: list[dict], max_turns: int = 6):
    history = []
    recent = messages[-(max_turns * 2) :]
    for msg in recent:
        if msg["role"] == "user":
            history.append(HumanMessage(content=msg["content"]))
        elif msg["role"] == "assistant":
            history.append(AIMessage(content=msg["content"]))
    return history


def answer_question(
    question: str,
    api_key: str,
    model_name: str,
    top_k: int,
    temperature: float,
    chat_history: list,
    language: str,
    use_hybrid: bool,
) -> tuple[str, list[Document]]:
    if use_hybrid:
        docs = hybrid_search(question, api_key, top_k=top_k)
    else:
        vector_store = load_vector_store(api_key)
        docs = vector_store.similarity_search(question, k=top_k)

    if not docs:
        return "I couldn't find any relevant excerpts in the uploaded documents.", []

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{question}"),
        ]
    )
    llm = get_llm(api_key, model_name=model_name, temperature=temperature)
    chain = prompt | llm
    response = chain.invoke(
        {
            "context": format_context(docs),
            "chat_history": chat_history,
            "question": question,
            "language": language,
        }
    )
    return extract_response_text(response.content), docs


def run_doc_action(
    prompt_template: str,
    api_key: str,
    model_name: str,
    temperature: float,
    language: str,
    max_chunks: int = 10,
) -> str:
    vector_store = load_vector_store(api_key)
    docs = vector_store.similarity_search(
        "main overview key points summary skills experience projects differences",
        k=max_chunks,
    )
    if not docs:
        return "No content available."

    prompt = ChatPromptTemplate.from_messages([("human", prompt_template)])
    llm = get_llm(api_key, model_name=model_name, temperature=temperature)
    chain = prompt | llm
    response = chain.invoke(
        {"context": format_context(docs), "language": language}
    )
    return extract_response_text(response.content)


def format_chat_export(messages: list[dict]) -> str:
    lines = ["RAG Document Q&A Chatbot - Chat Transcript", "=" * 45, ""]
    for msg in messages:
        role = "USER" if msg["role"] == "user" else "ASSISTANT"
        lines.append(f"[{role}]")
        lines.append(msg["content"])
        if msg.get("sources"):
            lines.append("Sources:")
            for s in msg["sources"]:
                lines.append(f"  - {s['source']} (Page {s['page']})")
        lines.append("")
    return "\n".join(lines)


def render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)} excerpts)"):
        for idx, src in enumerate(sources, start=1):
            st.markdown(f"**{idx}. {src['source']} — Page {src['page']}**")
            st.caption(src["content"])


def main() -> None:
    st.set_page_config(
        page_title="Multimodal RAG Assistant",
        page_icon="📄",
        layout="wide",
    )

    st.title("📄 Smart Document Q&A Chatbot")
    st.caption(
        "Powered by LangChain, Google Gemini, FAISS + BM25 Hybrid Search, & Streamlit | Supports PDF, TXT, CSV, URLs & Voice"
    )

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
        st.header("Documents & Links")
        uploaded_files = st.file_uploader(
            "Upload PDF, TXT, or CSV files",
            type=["pdf", "txt", "csv"],
            accept_multiple_files=True,
        )
        web_url = st.text_input(
            "Or paste a Web URL / YouTube Link",
            placeholder="https://...",
        )

        if st.button(
            "Process & Index Sources",
            type="primary",
            use_container_width=True,
            disabled=not (uploaded_files or web_url.strip()),
        ):
            with st.spinner("Reading sources and building Hybrid Index..."):
                try:
                    documents: list[Document] = []
                    skipped_files: list[str] = []

                    if uploaded_files:
                        file_docs, skipped_files = extract_documents_from_files(uploaded_files)
                        documents.extend(file_docs)

                    if web_url.strip():
                        url_docs, url_err = extract_documents_from_url(web_url)
                        if url_err:
                            st.warning(url_err)
                        documents.extend(url_docs)

                    if not documents:
                        st.warning("No extractable text was found.")
                    else:
                        chunks = split_documents(documents)
                        build_and_save_index(chunks, api_key)
                        st.session_state.messages = []
                        st.success(
                            f"Indexed {len(chunks)} chunks from {len(documents)} page(s)/source(s)."
                        )
                        if skipped_files:
                            st.warning(
                                "Skipped empty files: " + ", ".join(skipped_files)
                            )
                except Exception as exc:
                    st.error(f"Failed to index sources: {exc}")

        if index_exists():
            st.success("Index is ready (`faiss_index/`).")
        else:
            st.info("No index yet. Upload files or add a URL and click **Process & Index Sources**.")

        st.divider()
        st.header("Settings")
        language = st.selectbox("Response Language", options=list(LANGUAGE_MAP.keys()), index=0)
        enable_voice_output = st.checkbox("Enable Voice Output (TTS)", value=True)
        use_hybrid = st.checkbox("Use Hybrid Search (FAISS + BM25)", value=True)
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
        st.header("Quick Actions")
        if st.button("Summarize Document", use_container_width=True, disabled=not index_exists()):
            with st.spinner("Generating summary..."):
                try:
                    summary = run_doc_action(SUMMARY_PROMPT, api_key, model_name, temperature, language)
                    audio = text_to_speech_bytes(summary, LANGUAGE_MAP[language]) if enable_voice_output else None
                    st.session_state.messages.append({"role": "user", "content": "Give me a summary of the indexed documents."})
                    st.session_state.messages.append({"role": "assistant", "content": summary, "sources": [], "audio": audio})
                    st.rerun()
                except Exception as exc:
                    st.error(f"Summary error: {exc}")

        if st.button("Generate 5 MCQs Quiz", use_container_width=True, disabled=not index_exists()):
            with st.spinner("Generating quiz..."):
                try:
                    quiz = run_doc_action(QUIZ_PROMPT, api_key, model_name, temperature, language)
                    st.session_state.messages.append({"role": "user", "content": "Generate 5 MCQs from the indexed documents."})
                    st.session_state.messages.append({"role": "assistant", "content": quiz, "sources": []})
                    st.rerun()
                except Exception as exc:
                    st.error(f"Quiz error: {exc}")

        if st.button("Compare Documents", use_container_width=True, disabled=not index_exists()):
            with st.spinner("Comparing documents..."):
                try:
                    comparison = run_doc_action(COMPARE_PROMPT, api_key, model_name, temperature, language, max_chunks=12)
                    st.session_state.messages.append({"role": "user", "content": "Compare the indexed documents and highlight key differences."})
                    st.session_state.messages.append({"role": "assistant", "content": comparison, "sources": []})
                    st.rerun()
                except Exception as exc:
                    st.error(f"Compare error: {exc}")

        if st.session_state.messages:
            transcript = format_chat_export(st.session_state.messages)
            st.download_button(
                label="Download Chat (.txt)",
                data=io.BytesIO(transcript.encode("utf-8")),
                file_name="rag_chat_history.txt",
                mime="text/plain",
                use_container_width=True,
            )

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

    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and message.get("audio"):
                st.audio(message["audio"], format="audio/mp3")
            if message["role"] == "assistant" and message.get("sources"):
                render_sources(message["sources"])

    # Voice Input Bar
    audio_input = st.audio_input("Ask by voice (optional)")
    voice_prompt = None
    if audio_input is not None:
        audio_bytes = audio_input.getvalue()
        last_audio = st.session_state.get("last_audio_bytes")
        if audio_bytes != last_audio:
            st.session_state["last_audio_bytes"] = audio_bytes
            with st.spinner("Transcribing your voice question..."):
                try:
                    voice_prompt = transcribe_audio_with_gemini(audio_bytes, api_key, model_name)
                except Exception as exc:
                    st.error(f"Voice transcription error: {exc}")

    text_prompt = st.chat_input("Ask a question or follow-up about your documents...")
    prompt = voice_prompt or text_prompt

    if prompt:
        if not index_exists():
            st.warning("Please upload and process at least one file or URL first.")
            st.stop()

        prior_history = build_chat_history(st.session_state.messages)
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
                        chat_history=prior_history,
                        language=language,
                        use_hybrid=use_hybrid,
                    )
                    sources = [
                        {
                            "source": doc.metadata.get("source", "Unknown"),
                            "page": doc.metadata.get("page", "?"),
                            "content": doc.page_content,
                        }
                        for doc in docs
                    ]
                    audio_bytes_out = (
                        text_to_speech_bytes(answer, LANGUAGE_MAP[language])
                        if enable_voice_output
                        else None
                    )
                    st.markdown(answer)
                    if audio_bytes_out:
                        st.audio(audio_bytes_out, format="audio/mp3")
                    render_sources(sources)
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": answer,
                            "sources": sources,
                            "audio": audio_bytes_out,
                        }
                    )
                except Exception as exc:
                    st.error(f"Error generating answer: {exc}")


if __name__ == "__main__":
    main()