import io
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader


# ---- settings ----

EMBED_MODEL = "models/gemini-embedding-001"
CHAT_MODEL = "gemini-3.5-flash-lite"

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
TOP_K = 4

FALLBACK = "I don't have that information in the documents."


# ---- read documents ----

def read_file(name, data):
    """Turn one file into Documents. One Document per PDF page."""

    suffix = Path(name).suffix.lower()
    docs = []

    if suffix == ".pdf":
        for number, page in enumerate(PdfReader(io.BytesIO(data)).pages, 1):
            text = page.extract_text() or ""

            if text.strip():
                docs.append(
                    Document(
                        page_content=text,
                        metadata={"source": name, "page": number}
                    )
                )

    elif suffix in (".txt", ".md"):
        docs.append(
            Document(
                page_content=data.decode("utf-8", errors="ignore"),
                metadata={"source": name, "page": 1}
            )
        )

    return docs


# ---- load built-in documents ----


def load_folder(folder="knowledge_base"):
    docs = []

    folder_path = Path(folder)

    # Resolve the folder relative to this Python file
    if not folder_path.is_absolute():
        folder_path = Path(__file__).resolve().parent / folder_path

    for path in sorted(folder_path.glob("*")):
        if path.is_file():
            docs += read_file(path.name, path.read_bytes())

    return docs


# ---- load visitor uploads ----

def load_uploads(files):
    return [
        d
        for f in files
        for d in read_file(f.name, f.getvalue())
    ]


# ---- create embeddings and vector store ----

def build_store(docs, api_key):
    embeddings = GoogleGenerativeAIEmbeddings(
        model=EMBED_MODEL,
        google_api_key=api_key
    )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    chunks = splitter.split_documents(docs)

    return InMemoryVectorStore.from_documents(
        chunks, embeddings
    ), len(chunks)


# ---- create Gemini chat model ----

def make_llm(api_key):
    return ChatGoogleGenerativeAI(
        model=CHAT_MODEL,
        temperature=0.1,
        google_api_key=api_key
    )


# ---- retrieve and generate an answer ----


def ask(question, store, llm):
    docs = store.as_retriever(
        search_kwargs={"k": TOP_K}
    ).invoke(question)

    context = "\n\n".join(
        f"[{i}] File: {d.metadata.get('source', 'Unknown')}, "
        f"Page: {d.metadata.get('page', 'Unknown')}\n"
        f"{d.page_content}"
        for i, d in enumerate(docs, 1)
    )

    prompt = f"""You answer questions based ONLY on the sources below.
Cite facts using source numbers like [1].
If the sources do not contain the answer, reply exactly:
"{FALLBACK}"

Sources:
{context}

Question:
{question}

Answer:"""

    response = llm.invoke(prompt)
    content = response.content

    # Gemini may return text as a string or as a list of blocks.
    if isinstance(content, str):
        answer = content

    elif isinstance(content, list):
        text_parts = []

        for block in content:
            if isinstance(block, str):
                text_parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                text_parts.append(block.get("text", ""))

        answer = "\n".join(text_parts).strip()

    else:
        answer = str(content)

    return answer, docs
