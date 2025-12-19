import requests
import streamlit as st

NOT_FOUND_MESSAGE = "I cannot find the answer to that question in the provided document."


def upload_pdf_to_backend(uploaded_file, backend_url: str) -> str:
    files = {
        "file": (
            uploaded_file.name,
            uploaded_file.read(),
            uploaded_file.type or "application/pdf",
        )
    }
    resp = requests.post(f"{backend_url}/upload", files=files, timeout=120)
    resp.raise_for_status()
    return resp.json().get("message", "PDF ingested successfully.")


def ask_backend(question: str, backend_url: str) -> str:
    resp = requests.post(
        f"{backend_url}/ask", json={"question": question}, timeout=120
    )
    if resp.status_code == 400:
        raise ValueError(resp.json().get("detail", "Invalid request"))
    resp.raise_for_status()
    return resp.json().get("answer", NOT_FOUND_MESSAGE)


def init_session_state():
    st.session_state.setdefault("pdf_ingested", False)
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault(
        "backend_url", "http://localhost:8000/api/rag"
    )


def build_app():
    st.set_page_config(
        page_title="Local Document Q&A (RAG)",
        page_icon="📄",
        layout="centered",
    )

    init_session_state()

    st.title("📄 Local Document Q&A Assistant")
    st.caption(
        "Upload a PDF and ask questions. Answers are strictly limited to the document content."
    )

    with st.sidebar:
        st.header("⚙️ Configuration")
        backend_url = st.text_input(
            "Backend URL",
            value=st.session_state.backend_url,
        )
        st.session_state.backend_url = backend_url.rstrip("/")

    st.divider()

    # ------------------ STEP 1: PDF UPLOAD ------------------
    st.subheader("1️⃣ Upload Document")

    uploaded_file = st.file_uploader(
        "Upload a PDF file",
        type=["pdf"],
        disabled=st.session_state.pdf_ingested,
    )

    if uploaded_file and not st.session_state.pdf_ingested:
        if st.button("📥 Ingest PDF", use_container_width=True):
            with st.spinner("Ingesting document..."):
                try:
                    msg = upload_pdf_to_backend(
                        uploaded_file, st.session_state.backend_url
                    )
                    st.session_state.pdf_ingested = True
                    st.session_state.messages = []
                    st.success(msg)
                except Exception as exc:
                    st.error(f"Failed to ingest PDF: {exc}")

    if st.session_state.pdf_ingested:
        st.success("✅ Document ingested. You can now chat with it.")

    st.divider()

    # ------------------ STEP 2: CHAT INTERFACE ------------------
    st.subheader("2️⃣ Ask Questions")

    if not st.session_state.pdf_ingested:
        st.info("Please upload and ingest a PDF to start chatting.")
        return

    # Display chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Chat input
    user_question = st.chat_input("Ask a question about the document...")

    if user_question:
        # Show user message
        st.session_state.messages.append(
            {"role": "user", "content": user_question}
        )
        with st.chat_message("user"):
            st.markdown(user_question)

        # Get assistant response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    answer = ask_backend(
                        user_question, st.session_state.backend_url
                    )
                except Exception:
                    answer = NOT_FOUND_MESSAGE

                st.markdown(answer)
                st.session_state.messages.append(
                    {"role": "assistant", "content": answer}
                )


if __name__ == "__main__":
    build_app()
