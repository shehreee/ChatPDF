# app.py
import os
import streamlit as st
from vectorstore import VectorStore
from utils import extract_text_from_pdf
import openai

# ---- Config ----
OPENAI_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_KEY:
    st.warning("Set OPENAI_API_KEY as an environment variable before running.")
openai.api_key = OPENAI_KEY

st.set_page_config(page_title="RAG PDF Chatbot (Advanced)", layout="wide")
st.title("📚 RAG PDF Chatbot — multi-document + metadata + chat")

# Persistent vector store path
STORE_DIR = "vs_store"

# Session state
if "vs" not in st.session_state:
    st.session_state.vs = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  # list of (user, assistant)

st.sidebar.header("Documents")
uploaded = st.sidebar.file_uploader("Upload one or more PDFs", type=["pdf"], accept_multiple_files=True)
if st.sidebar.button("Process & Index PDFs"):
    if not uploaded:
        st.sidebar.error("Upload at least one PDF.")
    else:
        vs = VectorStore(path=STORE_DIR)
        for f in uploaded:
            text_pages = extract_text_from_pdf(f)
            vs.add_document(text_pages, source=f.name)
        vs.save()
        st.session_state.vs = vs
        st.sidebar.success("Documents indexed!")

# Load existing store if exists
if st.sidebar.button("Load existing index"):
    vs = VectorStore(path=STORE_DIR)
    ok = vs.load()
    if ok:
        st.session_state.vs = vs
        st.sidebar.success("Index loaded.")
    else:
        st.sidebar.error("No saved index found in " + STORE_DIR)

st.sidebar.markdown("---")
st.sidebar.write("Index stats:")
if st.session_state.vs and st.session_state.vs.count() > 0:
    st.sidebar.write(f"- chunks: {st.session_state.vs.count()}")
else:
    st.sidebar.write("- no index")

# Main chat area
col1, col2 = st.columns([3,1])

with col1:
    query = st.text_input("Ask a question about the uploaded documents:")
    top_k = st.slider("Top K retrieved chunks", 1, 10, 3)
    temperature = st.slider("Generation temperature", 0.0, 1.0, 0.0, 0.1)
    if st.button("Ask") and query:
        if not st.session_state.vs or st.session_state.vs.count() == 0:
            st.error("No indexed documents. Upload & process PDFs first.")
        else:
            # Retrieve
            hits = st.session_state.vs.similarity_search(query, top_k=top_k)
            context = "\n\n---\n\n".join([f"Source: {h['source']}, page: {h['page']}\n\n{h['text']}" for h in hits])

            # Build prompt/messages
            system_msg = "You are an assistant that answers user questions using ONLY the provided context. If answer is not present, say 'I don't know based on the provided documents.' Keep answers concise."
            user_msg = f"Context:\n{context}\n\nQuestion: {query}\nAnswer:"

            # include simple chat history optionally
            messages = [{"role":"system", "content": system_msg}]
            for u,a in st.session_state.chat_history[-6:]:
                messages.append({"role":"user","content":u})
                messages.append({"role":"assistant","content":a})
            messages.append({"role":"user","content":user_msg})

            # Call OpenAI ChatCompletion
            with st.spinner("Generating answer..."):
                resp = openai.ChatCompletion.create(
                    model="gpt-3.5-turbo",
                    messages=messages,
                    temperature=temperature,
                    max_tokens=400
                )
                answer = resp["choices"][0]["message"]["content"].strip()

            # Save to history and display
            st.session_state.chat_history.append((query, answer))

            st.markdown("**Answer:**")
            st.write(answer)

            st.markdown("**Retrieved passages (sources):**")
            for idx, h in enumerate(hits, 1):
                st.markdown(f"- **{idx}.** `{h['source']}` (page {h['page']}) — {h['text'][:300].strip()}...")

with col2:
    st.markdown("## Chat history")
    if st.session_state.chat_history:
        for i, (u,a) in enumerate(reversed(st.session_state.chat_history[-20:])):
            st.markdown(f"**User:** {u}")
            st.markdown(f"**Bot:** {a}")
            st.markdown("---")
    else:
        st.write("No chats yet.")

    if st.button("Clear history"):
        st.session_state.chat_history = []
        st.experimental_rerun()
