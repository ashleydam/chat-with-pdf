# 🧠 Chat with Your PDFs — Local RAG App

A **GenAI-powered document assistant** built using:
- 🦙 LangChain + FAISS (local vector store)
- 🤗 Hugging Face Transformers (Flan-T5 for text generation)
- 🧾 PyPDF2 + OCR (via Tesseract for scanned PDFs)
- ⚙️ Streamlit frontend

## 🚀 Features
- Multi-PDF upload and querying
- Persistent FAISS index
- OCR fallback for scanned/image PDFs
- Local privacy — no cloud upload
- Works fully offline

## 🛠️ Setup
```bash
git clone https://github.com/ashleydam/chat-with-pdf.git
cd chat-with-pdf
python -m venv venv
.\venv\Scripts\Activate
pip install -r requirements.txt
streamlit run streamlit_app.py
