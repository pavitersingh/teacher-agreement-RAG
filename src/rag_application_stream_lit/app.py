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

# max_tokens=4096 prevents reasoning models from returning blank answers
llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0, max_tokens=4096)

def expand_queries(question: str) -> list[str]:
    expansion_prompt = (
        "Convert the user's question about a Quebec Teacher Collective Agreement into 3 short search queries "
        "using formal agreement terms (e.g., replace 'mat leave' with 'maternity leave benefits', "
        "'travel benefit' with 'outings transportation expenses dependent spouse'). "
        "Return ONLY the 3 queries, one per line, with no numbering or bullets.\n\n"
        f"User question: {question}"
    )
    res = llm.invoke(expansion_prompt)
    queries = [q.strip() for q in res.content.splitlines() if q.strip()]
    return [question] + queries[:3]

user_query = st.text_input("Ask a question about the 2023–2028 Teacher Agreement:")

if user_query:
    with st.spinner("Searching clauses and generating answer..."):
        search_queries = expand_queries(user_query)

        # Retrieve chunks across all expanded queries and deduplicate
        seen = set()
        rel_chunks = []
        for q in search_queries:
            for chunk in vector_db.similarity_search(q, k=4):
                key = (chunk.metadata.get("page", 0), chunk.page_content[:100])
                if key not in seen:
                    seen.add(key)
                    rel_chunks.append(chunk)

        retrieved_context = "\n\n".join(
            [f"[Page {chunk.metadata.get('page', 0) + 1}]: {chunk.page_content}" for chunk in rel_chunks]
        )
        full_context = f"[Page 1 - Cover/Title Page]:\n{cover_text}\n\n{retrieved_context}"

        prompt = (
            "You are a precise assistant for the Cree School Board Teacher Collective Agreement (2023–2028). "
            "If the user refers to 'the policy' or 'the document', treat it as this collective agreement.\n"
            "Answer strictly based on the context below. Always cite the exact Page number and Clause number "
            "(e.g., Clause 12-4.02, Page 228) for every fact. If multiple clauses interact (for example, "
            "maternity leave rules and outing/travel rules), explain how they combine.\n\n"
            f"Context:\n{full_context}\n\n"
            f"Question: {user_query}"
        )
        response = llm.invoke(prompt)

        st.write("### Answer")
        if response.content:
            st.write(response.content)
        else:
            st.warning("The model returned an empty response. Try rephrasing or asking a more specific question.")

        with st.expander("View Search Queries & Retrieved Context Chunks"):
            st.markdown("**Generated Search Queries:**")
            st.write(search_queries)
            for i, chunk in enumerate(rel_chunks, 1):
                st.markdown(f"**Chunk {i} (Page {chunk.metadata.get('page', 0) + 1}):**")
                st.text(chunk.page_content)
