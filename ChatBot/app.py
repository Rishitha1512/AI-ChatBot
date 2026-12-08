import streamlit as st

from rag_core import (
    load_folder,
    load_uploads,
    build_store,
    make_llm,
    ask,
    FALLBACK
)


# ---- page settings ----

st.set_page_config(
    page_title="AI Knowledge Assistant",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 AI Knowledge Assistant")
st.write(
    "Ask questions about Artificial Intelligence "
    "and get answers grounded in your documents."
)


# ---- visitor API key ----

api_key = st.text_input(
    "Enter your Gemini API key",
    type="password",
    help="Your key is used for this session and is not saved by this app."
)

st.caption(
    "Get your API key from Google AI Studio. "
    "Never share your key with anyone."
)


# ---- optional document uploads ----

uploaded_files = st.file_uploader(
    "Upload your own documents (optional)",
    type=["pdf", "txt", "md"],
    accept_multiple_files=True
)


# ---- build knowledge base ----

if st.button("Build my knowledge base"):
    if not api_key.strip():
        st.error("Please enter your Gemini API key first.")

    else:
        with st.spinner("Reading documents and creating embeddings..."):

            if uploaded_files:
                documents = load_uploads(uploaded_files)
            else:
                documents = load_folder()

            if not documents:
                st.error("No readable documents found.")
                st.stop()

            store, chunk_count = build_store(
                documents,
                api_key.strip()
            )

            st.session_state.store = store
            st.session_state.llm = make_llm(api_key.strip())
            st.session_state.ready = True
            st.session_state.chunk_count = chunk_count

        st.success(
            f"Knowledge base ready! Created {chunk_count} chunks."
        )


# ---- chat interface ----

if st.session_state.get("ready", False):

    st.divider()

    st.subheader("Ask your documents")

    question = st.chat_input("Ask a question about Artificial Intelligence...")

    if question:

        with st.spinner("Searching your documents..."):

            answer, sources = ask(
                question,
                st.session_state.store,
                st.session_state.llm
            )

        st.chat_message("user").write(question)

        st.chat_message("assistant").write(answer)

        if sources and answer.strip() != FALLBACK:

            with st.expander("View sources"):

                for doc in sources:
                    st.write(
                        f"**File:** {doc.metadata.get('source', 'Unknown')}"
                    )
                    st.write(
                        f"**Page:** {doc.metadata.get('page', 'Unknown')}"
                    )
                    st.write(doc.page_content[:500])
                    st.divider()
