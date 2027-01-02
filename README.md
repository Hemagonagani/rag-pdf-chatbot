# Multimodal Smart Document Q&A Chatbot (RAG)
![App Demo](Screenshot%20(202).png)
An end-to-end **Multimodal Retrieval-Augmented Generation (RAG)** assistant built with **Python, LangChain, Google Gemini, FAISS + BM25 Hybrid Search, and Streamlit**. Upload documents or paste links, ask questions by **text or voice**, and receive grounded answers with **source citations** and **audio playback** in multiple languages.

## Key Features
- **Multi-Source Ingestion:** Supports PDF, TXT, CSV files, Web URLs, and YouTube video transcripts.
- **Hybrid Search Retrieval:** Combines **FAISS** semantic vector search with **BM25** keyword search for higher accuracy.
- **Voice Interaction:** Built-in **Speech-to-Text** (`st.audio_input` + Gemini) and **Text-to-Speech** (`gTTS`) audio playback.
- **Multi-Language Support:** Get answers and voice output in **English, Telugu, and Hindi**.
- **Quick AI Actions:** One-click **Document Summarization**, **5-MCQ Quiz Generator**, and **Document Comparison Mode**.
- **Grounded Answers & Citations:** Displays exact source filenames/URLs, page numbers, and retrieved excerpts.
- **Chat Memory & Export:** Supports follow-up questions and one-click `.txt` transcript downloads.

## Tech Stack
- **Frontend:** Streamlit
- **LLM & Embeddings:** Google Gemini API (`gemini-3.5-flash-lite`, `gemini-embedding-001`)
- **Framework:** LangChain
- **Retrieval:** FAISS + BM25 (`rank_bm25`)
- **Voice & Parsing:** `gTTS`, `pypdf`, `youtube-transcript-api`, `beautifulsoup4`

## Run Locally
```bash
git clone https://github.com/Hemagonagani/rag-pdf-chatbot.git
cd rag-pdf-chatbot
pip install -r requirements.txt
