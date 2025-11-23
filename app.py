import streamlit as st

# LangChain community modules
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama

# Core LCEL
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough


st.set_page_config(page_title="Offline RAG PDF QA", layout="wide")
st.title("📄 Offline PDF RAG (FAISS + LLaMA3 + LangChain 2025)")


# ---------------------------------------
# Format docs for LLM
# ---------------------------------------
def format_docs(docs):
    return "\n\n".join([d.page_content for d in docs])


# ---------------------------------------
# Load embeddings
# ---------------------------------------
@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


# ---------------------------------------
# Build vector store
# ---------------------------------------
def build_vectorstore(pdf_path):
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
    )
    chunks = splitter.split_documents(docs)

    embeddings = load_embeddings()
    vectorstore = FAISS.from_documents(chunks, embeddings)

    return vectorstore


uploaded = st.file_uploader("Upload a PDF", type=["pdf"])

if uploaded:
    with open("temp.pdf", "wb") as f:
        f.write(uploaded.read())

    st.success("PDF uploaded!")

    st.write("🔍 Building FAISS index...")
    vectorstore = build_vectorstore("temp.pdf")
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    llm = Ollama(model="llama3", temperature=0.0)

    # Prompt for LLM
    prompt = PromptTemplate.from_template("""
You are an offline assistant. Use ONLY the context provided below.

If the answer is not found, say:
"I could not find that in the document."

Context:
{context}

Question: {question}

Answer:
""")

    # FIXED: LCEL pipeline with correct context formatting
    rag_chain = (
        RunnableParallel(
            context=retriever,
            question=RunnablePassthrough()
        )
        | {
            "context": lambda x: format_docs(x["context"]),
            "question": lambda x: x["question"],
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    question = st.text_input("Ask a question about the document:")

    if question:
        with st.spinner("🤖 Thinking locally using LLaMA3..."):
            answer = rag_chain.invoke(question)

        st.subheader("📘 Answer:")
        st.write(answer)

else:
    st.info("👆 Upload a PDF to begin.")
