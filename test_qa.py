from transformers import pipeline

# Load a free HuggingFace text-to-text model
qa_model = pipeline("text2text-generation", model="google/flan-t5-small")

# Context and Question
context = "Artificial Intelligence is the simulation of human intelligence in machines."
question = "What is AI?"

# Build prompt
prompt = f"Answer the question based on the context.\nContext: {context}\nQuestion: {question}"

# Generate answer
answer = qa_model(prompt, max_length=100, do_sample=True)[0]["generated_text"]

print("✅ Question:", question)
print("✅ Answer:", answer)
