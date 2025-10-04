from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings   # ✅ use new package
from transformers import pipeline

# -----------------------
# STEP 1: Read PDF
# -----------------------
reader = PdfReader("sample.pdf")   # make sure sample.pdf is in same folder
text = ""
for page in reader.pages:
    page_text = page.extract_text()
    if page_text:  # avoid NoneType errors
        text += page_text

print("✅ PDF Loaded")

# -----------------------
# STEP 2: Split into Chunks
# -----------------------
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
chunks = splitter.split_text(text)

# Convert chunks into Document objects
docs = [Document(page_content=chunk) for chunk in chunks]

print(f"✅ PDF split into {len(chunks)} chunks")

# -----------------------
# STEP 3: Create Embeddings + Store in FAISS
# -----------------------
embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
db = FAISS.from_documents(docs, embedding_model)

print("✅ Embeddings created and stored in FAISS")

# -----------------------
# STEP 4: Ask Question
# -----------------------
query = input("❓ Ask a question about your PDF: ")
retriever = db.as_retriever(search_type="similarity", search_kwargs={"k": 3})
relevant_docs = retriever.get_relevant_documents(query)

context = " ".join([doc.page_content for doc in relevant_docs])

# -----------------------
# STEP 5: Use HuggingFace Model to Generate Answer
# -----------------------
qa_model = pipeline("text2text-generation", model="google/flan-t5-small")

prompt = f"Answer the question based on the context.\nContext: {context}\nQuestion: {query}"

answer = qa_model(prompt, max_length=200, do_sample=True)[0]["generated_text"]

print("\n==============================")
print("✅ Question:", query)
print("✅ Answer:", answer)
print("==============================\n")
