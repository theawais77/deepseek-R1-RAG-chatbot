from flask import Flask, request, jsonify
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
import requests
app = Flask(__name__)
# -------------------------------
# Config
# -------------------------------
OLLAMA_URL = "http://localhost:11435/api/generate"
MODEL_NAME = "deepseek-r1:1.5b"
TOP_K = 3
# -------------------------------
# Load documents
# -------------------------------
documents = [
    "DeepSeek is a powerful code and text language model.",
    "Retrieval-Augmented Generation (RAG) combines document retrieval with language generation.",
    "FAISS is a library that enables fast similarity search on dense vectors.",
    "Ollama allows running large language models locally via an API.",
    "Sentence Transformers are used to convert text into embeddings for semantic search.",
]
# -------------------------------
# Set up model and vector index
# -------------------------------
print("Loading SentenceTransformer model...")
embedder = SentenceTransformer("all-MiniLM-L6-v2")
doc_embeddings = embedder.encode(documents, convert_to_tensor=False)
dim = len(doc_embeddings[0])
index = faiss.IndexFlatL2(dim)
index.add(np.array(doc_embeddings))
# -------------------------------
# Flask route
# -------------------------------
@app.route("/query", methods=["POST"])
def query():
    data = request.get_json()
    question = data.get("question")
    if not question:
        return jsonify({"error": "Missing 'question' field"}), 400
    query_embedding = embedder.encode([question])
    D, I = index.search(np.array(query_embedding), TOP_K)
    retrieved_docs = [documents[i] for i in I[0]]
    context = "\n".join(retrieved_docs)
    prompt = f"""Use the following context to answer the question.
Context:
{context}
Question: {question}
Answer:"""
    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL_NAME,
            "prompt": prompt,
            "stream": False
        }
    )
    try:
        result = response.json()
        return jsonify({
            "answer": result.get("response", ""),
            "context": retrieved_docs
        })
    except Exception as e:
        return jsonify({"error": "Failed to get valid response from Ollama", "details": str(e)}), 500
# -------------------------------
# Health Check
# -------------------------------
@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})
# -------------------------------
# Start Flask
# -------------------------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)