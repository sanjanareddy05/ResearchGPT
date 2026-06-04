import streamlit as st
import os
import time
import subprocess

from src.retriever import get_retriever
from src.llm import generate_answer

st.set_page_config(
    page_title="ResearchGPT",
    page_icon="📚",
    layout="wide"
)

st.title("📚 ResearchGPT")

# =====================
# SIDEBAR
# =====================

st.sidebar.header("ResearchGPT")
st.sidebar.write("Chat with your research papers")

uploaded_files = st.sidebar.file_uploader(
    "Upload PDFs",
    type=["pdf"],
    accept_multiple_files=True
)

if uploaded_files:

    for uploaded_file in uploaded_files:

        save_path = os.path.join(
            "data",
            "papers",
            uploaded_file.name
        )

        with open(save_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

    st.sidebar.success(
        "PDF uploaded successfully"
    )

if st.sidebar.button("Build Index"):

    subprocess.run(
        ["python", "build_index.py"]
    )

    st.sidebar.success(
        "Index rebuilt successfully"
    )

# =====================
# CHAT HISTORY
# =====================

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:

    with st.chat_message(
        message["role"]
    ):
        st.write(
            message["content"]
        )

# =====================
# CHAT INPUT
# =====================

prompt = st.chat_input(
    "Ask a question about your papers"
)

if prompt:

    st.session_state.messages.append(
        {
            "role": "user",
            "content": prompt
        }
    )

    with st.chat_message("user"):
        st.write(prompt)

    start_time = time.time()

    retriever = get_retriever()

    docs = retriever.invoke(prompt)

    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    answer = generate_answer(
        context,
        prompt
    )

    latency = time.time() - start_time

    with st.chat_message("assistant"):
        st.write(answer)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer
        }
    )

    st.sidebar.metric(
        "Response Time",
        f"{latency:.2f}s"
    )

    st.sidebar.subheader(
        "Sources"
    )

    for doc in docs:

        source = doc.metadata.get(
            "source",
            "Unknown"
        )

        page = doc.metadata.get(
            "page",
            0
        )

        filename = os.path.basename(
            source
        )

        st.sidebar.write(
            f"📄 {filename} | Page {page+1}"
        )