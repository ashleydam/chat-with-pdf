from sentence_transformers import SentenceTransformer

# Load a HuggingFace embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Example text
text = "Artificial Intelligence is the simulation of human intelligence in machines."

# Convert text → vector (embedding)
embedding = model.encode(text)

print("✅ Vector length:", len(embedding))   # should be 384
print("✅ First 5 numbers:", embedding[:5]) # just to peek
