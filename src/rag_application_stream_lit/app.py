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
    cover_text = text_data[0].page_content if text_data else ""

    chunks = RecursiveCharacterTextSplitter(
        chunk_size=1200, chunk_overlap=200
    ).split_documents(text_data)
    embed_model = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")
    db = Chroma.from_documents(documents=chunks, embedding=embed_model)
    return db, cover_text

vector_db, cover_text = setup_vector_db()
llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)

user_query = st.text_input("Ask a question about the 2023–2028 Teacher Agreement:")

if user_query:
    with st.spinner("Searching and generating answer..."):
        # MMR retrieves diverse chunks across the whole 300+ page agreement
        rel_chunks = vector_db.max_marginal_relevance_search(
            user_query, k=8, fetch_k=25
        )

        retrieved_context = "\n\n".join(
            [f"[Page {chunk.metadata.get('page', 0) + 1}]: {chunk.page_content}" for chunk in rel_chunks]
        )

        # Always include Page 1 (Cover/Title) so the LLM knows the overall document scope
        full_context = f"[Page 1 - Cover/Title Page]:\n{cover_text}\n\n{retrieved_context}"

        prompt = (
            "You are a precise assistant for a Quebec Teacher Collective Agreement (2023–2028). "
            "If the user refers to 'the policy' or 'the document', treat it as referring to this collective agreement as a whole, "
            "unless they ask about a specific provision.\n"
            "Answer strictly based on the context below. Always cite the exact Page number and Clause number "
            "(e.g., Clause 10-3.02, Page 198) for every fact.\n\n"
            f"Context:\n{full_context}\n\n"
            f"Question: {user_query}"
        )
        response = llm.invoke(prompt)
        st.write("### Answer")
        st.write(response.content)

        with st.expander("View Retrieved Context Chunks"):
            st.markdown("**Cover Context (Page 1):**")
            st.text(cover_text)
            for i, chunk in enumerate(rel_chunks, 1):
                st.markdown(f"**Chunk {i} (Page {chunk.metadata.get('page', 0) + 1}):**")
                st.text(chunk.page_content)
