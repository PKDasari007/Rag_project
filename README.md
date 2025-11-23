# Offline PDF RAG (LangChain + FAISS + LLaMA3 via Ollama)

This project is a completely offline Retrieval-Augmented Generation (RAG) app built with:

- Streamlit (UI)
- LangChain (RAG orchestration)
- PyPDFLoader (PDF parsing)
- FAISS (vector store)
- sentence-transformers (local embeddings)
- Ollama + LLaMA3 (local LLM, no external APIs)

Once models are downloaded the first time, everything runs fully offline on your Mac.

---

## 1. Setup (macOS)

### 1.1 Clone / Download

```bash
git clone <your-repo-url>.git
cd offline_rag_pdf
# Rag_project
