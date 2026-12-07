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
PDF_PATH = BASE_DIR / "NovaS.pdf"

st.title("NovaSphere PDF Assistant")

@st.cache_resource
def setup_vector_db():
    text_data = PyPDFLoader(str(PDF_PATH)).load()
    chunks = RecursiveCharacterTextSplitter(
        chunk_size=500, chunk_overlap=50
    ).split_documents(text_data)
    embed_model = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")
    return Chroma.from_documents(documents=chunks, embedding=embed_model)

vector_db = setup_vector_db()
llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)

user_query = st.text_input("Ask a question about NovaSphere:")

if user_query:
    with st.spinner("Searching and generating answer..."):
        rel_chunks = vector_db.similarity_search(user_query, k=3)
        context = "\n\n".join([chunk.page_content for chunk in rel_chunks])

        prompt = (
            f"Answer the question based strictly on the context below.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {user_query}"
        )
        response = llm.invoke(prompt)
        st.write("### Answer")
        st.write(response.content)
