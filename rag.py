import io
import numpy as np
from flask import Flask, request, jsonify, render_template
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import ollama

app = Flask(__name__)
embedder = SentenceTransformer("all-MiniLM-L6-v2")
store = {"chunks": [], "vectors": None}

def chunk(text, size=800, overlap=150):
    return [text[i:i+size] for i in range(0, len(text), size - overlap)]

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/upload", methods=["POST"])
def upload():
    try:
        f = request.files.get("pdf")
        if not f:
            return jsonify(error="No file"), 400
        reader = PdfReader(io.BytesIO(f.read()))
        text = "\n".join(p.extract_text() or "" for p in reader.pages)
        if not text.strip():
            return jsonify(error="No text found (scanned PDF?)"), 400
        store["chunks"] = chunk(text)
        store["vectors"] = embedder.encode(store["chunks"], normalize_embeddings=True)
        return jsonify(message=f"PDF ready ({len(store['chunks'])} chunks)")
    except Exception as e:
        print("UPLOAD ERROR:", repr(e))
        return jsonify(error=f"{type(e).__name__}: {e}"), 500

@app.route("/ask", methods=["POST"])
def ask():
    try:
        if store["vectors"] is None:
            return jsonify(error="Upload a PDF first"), 400
        q = request.json["question"]
        qv = embedder.encode([q], normalize_embeddings=True)[0]
        top = np.argsort(store["vectors"] @ qv)[-3:][::-1]
        context = "\n---\n".join(store["chunks"][i] for i in top)
        res = ollama.chat(model="llama3.2", messages=[{"role": "user", "content":
            f"Answer only from the context. If the answer isn't there, say so.\n\nContext:\n{context}\n\nQuestion: {q}"}])
        return jsonify(answer=res["message"]["content"])
    except Exception as e:
        print("ASK ERROR:", repr(e))
        return jsonify(error=f"{type(e).__name__}: {e}"), 500

if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)