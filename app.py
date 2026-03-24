import streamlit as st
import os
from dotenv import load_dotenv
load_dotenv()

apikey = os.getenv("API_KEY")

from rag_backend import (
    load_documents,
    chunk_documents,
    create_vector_db,
    retriever_search,
    generate_answer
)

from rag_backend import evaluate_with_llm

st.set_page_config(page_title="RAG Chatbot", layout="wide")

st.title("🤖 AI Customer Support Assistant")
st.caption("Upload documents and ask questions — powered by RAG")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

st.sidebar.header("📁 Upload Documents")

uploaded_file = st.sidebar.file_uploader(
    "Upload TXT or PDF", type=["txt", "pdf"]
)

url = st.sidebar.text_input("Enter Website URL")

process_btn = st.sidebar.button("Process")


if process_btn:
    st.sidebar.write("Processing...")

    docs = load_documents(uploaded_file, url)
    chunks = chunk_documents(docs)
    vector_db = create_vector_db(chunks)

    st.session_state.vector_db = vector_db

    if "vector_db" in st.session_state:
        st.sidebar.success("✅ Documents Loaded")
    else:
        st.sidebar.warning("⚠️ No documents loaded")
    
    if st.sidebar.button("🗑 Clear Chat"):
        st.session_state.messages = []
        st.rerun()

# Input box
user_input = st.chat_input("Ask your question...",disabled=("vector_db" not in st.session_state))

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})

    with st.chat_message("assistant"):
     with st.spinner("Thinking... 🤔"):
        if "vector_db" in st.session_state:
            results = retriever_search(user_input, st.session_state.vector_db)

            answer = generate_answer(
                user_input,
                results,
                st.session_state.messages,
                apikey
            )

            contexts = [doc.page_content for doc in results]
            eval_result = evaluate_with_llm(user_input, answer, contexts)

        else:
            answer = "Please upload and process documents first."
            eval_result = None

            
    contexts = [doc.page_content for doc in results]
    eval_result = evaluate_with_llm(user_input, answer, contexts)
    st.session_state.messages.append({"role": "assistant", "content": answer})

    st.markdown(answer)

    if "vector_db" in st.session_state and results:
        with st.expander("📄 Sources"):
            for i, doc in enumerate(results):
                st.markdown(f"**Source {i+1}:**")
                st.write(doc.page_content[:300] + "...")    
        if eval_result:
            st.markdown("### 📊 Evaluation")
            st.text(eval_result)