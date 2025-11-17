from flask import Flask, request, jsonify, render_template
from openai import OpenAI
from qdrant_client import QdrantClient

import os

app = Flask(__name__)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
client = OpenAI(api_key=OPENAI_API_KEY)
qdrant = QdrantClient(url="http://localhost:6333")

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    user_input = request.json["user_input"]

    emb = client.embeddings.create(
        model="text-embedding-3-small",
        input=user_input
    ).data[0].embedding

    results = qdrant.search(
        collection_name="docs",
        query_vector=emb,
        limit=5
    )

    print(results)

    context = "\n".join([
        f"Eszköz: {hit.payload.get('Megnevezés', 'N/A')}, "
        f"Telephely: {hit.payload.get('Telephely', 'N/A')}, "
        f"Eszköszszám: {hit.payload.get('Eszköz', 'N/A')}, "
        f"Mennyiség: {hit.payload.get('Mennyiség', 'N/A')}, "
        f"Beszerzési érték: {hit.payload.get('Besz. ért', 'N/A')}"
        f"Leltárszám: {hit.payload.get('Leltárszám', 'N/A')}, "
        for hit in results
    ])

    response = client.responses.create(
        model="gpt-4o-mini",
        input=f"A következő adatok alapján válaszolj magyarul:\n\n{context}\n\nKérdés: {user_input}"
    )

    return jsonify({"reply": response.output_text})
if __name__ == "__main__":
    app.run(debug=True)