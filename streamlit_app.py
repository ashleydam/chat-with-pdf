import os
import streamlit as st
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from transformers import pipeline
import pytesseract
from pdf2image import convert_from_path
from PIL import Image

# If Tesseract is not in PATH, manually set it:
# pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

st.set_page_config(page_title="Chat with your PDFs", layout="wide")
st.title("📚 Chat with your PDFs — local RAG (Multi-PDF + OCR)")

# ---------------- Sidebar ----------------
with st.sidebar:
    chunk_size = st.slider("Chunk size", 300, 1200, 700, 50)
    chunk_overlap = st.slider("Chunk overlap", 50, 300, 120, 10)
    top_k = st.slider("Top chunks to use", 1, 6, 4, 1)
    model_name = st.selectbox("Answer model", ["google/flan-t5-small", "google/flan-t5-base"], index=0)
    build_btn = st.button("🧱 Build / Rebuild Index")

uploaded_files = st.file_uploader("📄 Upload PDF(s)", type=["pdf"], accept_multiple_files=True)

if "db" not in st.session_state:
    st.session_state.db = None
if "gen" not in st.session_state:
    st.session_state.gen = pipeline("text2text-generation", model="google/flan-t5-small")

INDEX_DIR = "index"

# ---------- helpers ----------
def _normalize(s: str) -> str:
    return " ".join((s or "").split())

def _dedupe_docs(docs):
    seen = set()
    unique = []
    for d in docs:
        key = (d.metadata.get("source", "?"), d.metadata.get("page", "?"), _normalize(d.page_content))
        if key not in seen:
            seen.add(key)
            unique.append(d)
    return unique

def _postprocess_lines(text: str) -> str:
    lines, seen = [], set()
    for ln in (text or "").splitlines():
        t = ln.strip()
        lower = t.lower()
        if t and lower not in seen:
            lines.append(t)
            seen.add(lower)
    return "\n".join(lines).strip()

# ---------- OCR + text extraction ----------
def extract_from_multiple(files):
    all_pages = []
    for f in files:
        reader = PdfReader(f)
        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            if text.strip():
                all_pages.append((f.name, i + 1, text))
            else:
                # Fallback: OCR for image-based pages
                st.write(f"🧠 Running OCR on {f.name} (page {i+1})...")
                images = convert_from_path(f.name, first_page=i+1, last_page=i+1)
                ocr_text = ""
                for img in images:
                    ocr_text += pytesseract.image_to_string(img)
                if ocr_text.strip():
                    all_pages.append((f.name, i + 1, ocr_text))
    return all_pages

def to_docs(pages, csize, coverlap):
    splitter = RecursiveCharacterTextSplitter(chunk_size=csize, chunk_overlap=coverlap)
    docs = []
    for fname, page_num, text in pages:
        for chunk in splitter.split_text(text):
            docs.append(Document(page_content=chunk, metadata={"source": fname, "page": page_num}))
    return docs

# ---------- build or load index ----------
if uploaded_files and build_btn:
    with st.spinner("Building FAISS index..."):
        pages = extract_from_multiple(uploaded_files)
        docs = to_docs(pages, chunk_size, chunk_overlap)
        emb = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        db = FAISS.from_documents(docs, emb)

        if not os.path.exists(INDEX_DIR):
            os.makedirs(INDEX_DIR)
        db.save_local(INDEX_DIR)

        st.session_state.db = db
    st.success(f"Index built & saved ✅ ({len(docs)} chunks from {len(uploaded_files)} PDF(s))")

elif uploaded_files and not build_btn and st.session_state.db is None:
    if os.path.exists(INDEX_DIR):
        with st.spinner("Loading existing FAISS index from disk..."):
            emb = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
            db = FAISS.load_local(INDEX_DIR, emb, allow_dangerous_deserialization=True)
            st.session_state.db = db
        st.success("Index loaded from disk ✅")

# ---------- switch model ----------
if model_name and getattr(st.session_state.gen, "model", None) != model_name:
    with st.spinner(f"Loading {model_name}…"):
        st.session_state.gen = pipeline("text2text-generation", model=model_name)

# ---------- ask & answer ----------
if uploaded_files and st.session_state.db:
    q = st.text_input("❓ Ask a question about your PDFs:")
    if q:
        retriever = st.session_state.db.as_retriever(
            search_type="similarity",
            search_kwargs={"k": max(2, top_k)}
        )
        retrieved = retriever.get_relevant_documents(q)
        rel = _dedupe_docs(retrieved)[:top_k]

        context_blocks = []
        for d in rel:
            fname = d.metadata.get("source", "unknown.pdf")
            page = d.metadata.get("page", "?")
            context_blocks.append(f"[{fname} p{page}] " + _normalize(d.page_content))
        context = "\n\n".join(context_blocks)

        prompt = (
            "You are a precise assistant. Answer using ONLY the CONTEXT below.\n"
            "Rules:\n"
            "- Be concise (3–6 bullet points or a short paragraph).\n"
            "- Do not repeat phrases; avoid redundancy.\n"
            "- If the answer is not in the context, say: \"I don't know from the provided pages.\"\n"
            "- Mention file names and page tags, e.g., (HIPAA.pdf p5).\n\n"
            f"CONTEXT:\n{context}\n\n"
            f"QUESTION: {q}\n"
            "ANSWER:"
        )

        with st.spinner("Thinking…"):
            gen_out = st.session_state.gen(
                prompt,
                max_new_tokens=180,
                do_sample=False,
                num_beams=4,
                repetition_penalty=1.2
            )[0]["generated_text"].strip()

        answer = _postprocess_lines(gen_out)

        st.subheader("🤖 Answer")
        st.write(answer)

        st.subheader("🔎 Sources")
        for i, d in enumerate(rel, 1):
            fname = d.metadata.get("source", "unknown.pdf")
            page = d.metadata.get("page", "?")
            snippet = d.page_content[:300] + ("…" if len(d.page_content) > 300 else "")
            st.markdown(f"**{i}. {fname} — page {page}**\n\n> {snippet}")
else:
    st.info("Upload one or more PDFs and build (or load) the index to start.")
