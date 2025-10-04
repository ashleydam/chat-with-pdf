from langchain_community.vectorstores import FAISS
from langchain.docstore.document import Document
from langchain_community.embeddings import HuggingFaceEmbeddings

# Use HuggingFaceEmbeddings wrapper for SentenceTransformers
embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# Example documents
docs = [
    Document(page_content="Artificial Intelligence is about machines mimicking humans."),
    Document(page_content="Machine Learning is a subset of AI focused on learning from data."),
    Document(page_content="Deep Learning is a type of ML using neural networks.")
]

# Store in FAISS
db = FAISS.from_documents(docs, embedding_model)

# Query
query = "What is deep learning?"
retriever = db.as_retriever(search_type="similarity", search_kwargs={"k": 1})
result = retriever.get_relevant_documents(query)

print("✅ Query:", query)
print("✅ Best Match:", result[0].page_content)
