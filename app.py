import json
import os
from pathlib import Path
from typing import Any, Iterator

import requests
import streamlit as st

API_URL = os.getenv("RESEARCHGPT_API_URL", "http://localhost:8000").rstrip("/")
TIMEOUT = (5, 120)

st.set_page_config(page_title="ResearchGPT", page_icon="📚", layout="wide")
st.title("ResearchGPT")
st.caption("Research-paper question answering with page-level source citations")

if "messages" not in st.session_state:
    st.session_state.messages = []


def api_get(path: str) -> Any:
    response = requests.get(f"{API_URL}{path}", timeout=TIMEOUT)
    response.raise_for_status()
    return response.json()


with st.sidebar:
    st.header("ResearchGPT")
    st.caption(f"API: {API_URL}")
    provider = st.selectbox("Language model", ["ollama", "groq", "anthropic"])
    strategy = st.selectbox(
        "Retrieval strategy",
        ["hybrid", "hybrid_rerank", "dense", "bm25"],
    )
    uploads = st.file_uploader(
        "Upload research papers",
        type=["pdf"],
        accept_multiple_files=True,
    )
    if st.button("Upload PDFs", disabled=not uploads):
        try:
            files = [
                ("files", (upload.name, upload.getvalue(), "application/pdf"))
                for upload in uploads or []
            ]
            response = requests.post(
                f"{API_URL}/api/v1/documents/upload",
                files=files,
                timeout=TIMEOUT,
            )
            response.raise_for_status()
            st.success(
                "Queued " + ", ".join(job["job_id"] for job in response.json()["jobs"])
            )
        except requests.RequestException as error:
            st.error(f"Upload failed: {error}")

    st.subheader("Documents")
    try:
        documents = api_get("/api/v1/documents")["documents"]
        if not documents:
            st.caption("No documents indexed yet.")
        for document in documents:
            st.write(
                f"📄 {document['filename']} · "
                f"{document['page_count']} pages · "
                f"{document['chunk_count']} chunks"
            )
            if st.button("Delete", key=f"delete-{document['document_id']}"):
                try:
                    response = requests.delete(
                        f"{API_URL}/api/v1/documents/{document['document_id']}",
                        timeout=TIMEOUT,
                    )
                    response.raise_for_status()
                    st.rerun()
                except requests.RequestException as error:
                    st.error(f"Delete failed: {error}")
    except requests.RequestException:
        st.warning("Backend is unavailable. Start it with `uvicorn api.main:app --reload`.")

    with st.expander("Retrieval evaluation"):
        report_path = Path("reports/retrieval-summary.json")
        if report_path.exists():
            report = json.loads(report_path.read_text(encoding="utf-8"))
            st.caption(
                f"{report['dataset_size']} labeled questions · "
                f"top-{report['top_k']} · "
                f"{report['chunk_count']} chunks"
            )
            st.table(
                [
                    {"strategy": strategy, **metrics}
                    for strategy, metrics in report["summary"].items()
                ]
            )
        else:
            st.caption("Run `python -m scripts.evaluate` to create a benchmark report.")

    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Sources and retrieved excerpts"):
                for source in message["sources"]:
                    st.markdown(
                        f"**{source['filename']} · page {source['page']}**  \n"
                        f"{source['excerpt']}"
                    )
        if message.get("latency") is not None:
            st.caption(message["latency"])


def stream_chat(
    question: str, history: list[dict[str, str]]
) -> Iterator[str]:
    with requests.post(
        f"{API_URL}/api/v1/chat/stream",
        json={
            "question": question,
            "history": history,
            "provider": provider,
            "retrieval_strategy": strategy,
        },
        stream=True,
        timeout=TIMEOUT,
    ) as response:
        response.raise_for_status()
        event_name = ""
        for line in response.iter_lines(decode_unicode=True):
            if not line:
                continue
            if line.startswith("event:"):
                event_name = line[6:].strip()
            elif line.startswith("data:"):
                data = json.loads(line[5:].strip())
                if event_name == "token":
                    yield data["token"]
                elif event_name == "result":
                    st.session_state.last_result = data
                elif event_name == "error":
                    raise RuntimeError(data.get("detail", "Chat failed"))


question = st.chat_input("Ask a question about your papers")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            answer = st.write_stream(
                stream_chat(question, st.session_state.messages[:-1])
            )
            result = st.session_state.get("last_result", {})
            st.markdown(answer)
            if result.get("sources"):
                with st.expander("Sources and retrieved excerpts"):
                    for source in result["sources"]:
                        st.markdown(
                            f"**{source['filename']} · page {source['page']}**  \n"
                            f"{source['excerpt']}"
                        )
            if result:
                st.caption(
                    f"Model: {result.get('provider', provider)} · "
                    f"Retrieval: {result.get('retrieval_latency_seconds', 0):.2f}s · "
                    f"Generation: {result.get('generation_latency_seconds', 0):.2f}s"
                )
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "sources": result.get("sources", []),
                    "latency": (
                        f"Provider: {result.get('provider', provider)} · "
                        f"Retrieval {result.get('retrieval_latency_seconds', 0):.2f}s · "
                        f"Generation {result.get('generation_latency_seconds', 0):.2f}s"
                    ),
                }
            )
        except (requests.RequestException, RuntimeError) as error:
            st.error(f"Chat failed: {error}")
