from pathlib import Path
import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_community.vectorstores import Chroma

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
PDF_PATH = BASE_DIR / "agreement_2023_2028.pdf"

st.title("Teacher Agreement Assistant (2023–2028)")

if st.sidebar.button("Rebuild Vector DB"):
    st.cache_resource.clear()
    st.rerun()

@st.cache_resource
def setup_vector_db():
    if not PDF_PATH.exists():
        st.error(f"PDF not found at: {PDF_PATH}")
        st.stop()

    text_data = PyPDFLoader(str(PDF_PATH)).load()
    chunks = RecursiveCharacterTextSplitter(
        chunk_size=1200, chunk_overlap=200
    ).split_documents(text_data)
    embed_model = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")
    return Chroma.from_documents(documents=chunks, embedding=embed_model)

vector_db = setup_vector_db()
llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)

user_query = st.text_input("Ask a question about the 2023–2028 Teacher Agreement:")

if user_query:
    with st.spinner("Searching and generating answer..."):
        rel_chunks = vector_db.similarity_search(user_query, k=6)
        context = "\n\n".join(
            [f"[Page {chunk.metadata.get('page', 0) + 1}]: {chunk.page_content}" for chunk in rel_chunks]
        )

        prompt = (
            "Answer the question based strictly on the context below. "
            "Always cite the exact Page number and Clause number (e.g., Clause 10-3.02, Page 198) for every fact. "
            "If multiple provisions appear, distinguish the main collective agreement from specific sub-clauses.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {user_query}"
        )
        response = llm.invoke(prompt)
        st.write("### Answer")
        st.write(response.content)

        with st.expander("View Retrieved Context Chunks"):
            for i, chunk in enumerate(rel_chunks, 1):
                st.markdown(f"**Chunk {i} (Page {chunk.metadata.get('page', 0) + 1}):**")
                st.text(chunk.page_content)
