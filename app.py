import streamlit as st
from utils import load_and_split_docs
from rag_chain import build_chain
import tempfile
from dotenv import load_dotenv
load_dotenv()

st.set_page_config(page_title="RAG App", layout="centered")
st.title("🧠 Retrieval-Augmented Generation App")

uploaded_file = st.file_uploader("Upload a PDF document", type=["pdf"])

if uploaded_file:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    st.success("Document uploaded and processed.")
    docs = load_and_split_docs(tmp_path)
    qa_chain = build_chain(docs)

    query = st.text_input("Ask a question about the document:")
    if query:
        with st.spinner("Generating answer..."):
            result = qa_chain(query)
            st.subheader("📌 Answer:")
            st.write(result["result"])

            st.subheader("🔍 Sources:")
            for i, doc in enumerate(result["source_documents"]):
                st.markdown(f"**Source {i+1}:**")
                st.write(doc.page_content[:300] + "...")
