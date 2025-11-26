from flask import Flask, request, jsonify, render_template
from openai import OpenAI
from qdrant_client import QdrantClient
import os

app = Flask(__name__)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
client = OpenAI(api_key=OPENAI_API_KEY)

with open("qdrant_apikey.txt", "r") as f:
    qdrant_apikey = f.read().strip()

drant = QdrantClient(
    url="https://1c7efc20-5002-4d60-b768-3bfcb52eeb97.europe-west3-0.gcp.cloud.qdrant.io",
    api_key=qdrant_apikey
)

chat_history = []
MAX_HISTORY = 5

def get_limited_history():
    return chat_history[-MAX_HISTORY:]

embedding_cache = {}

def get_embedding(text):
    if text in embedding_cache:
        return embedding_cache[text]

    emb = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    ).data[0].embedding

    embedding_cache[text] = emb
    return emb

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    user_input = request.json.get("user_input", "")

    try:
        # Embedding lekérése
        emb = get_embedding(user_input)
    except Exception as e:
        print("Hiba az embedding létrehozásánál:", e)
        return jsonify({"reply": "Hiba történt az AI hívás során (embedding). Ellenőrizd az API kulcsot és a quota-t."}), 500

    try:
        # Qdrant keresés
        results = drant.search(
            collection_name="docs",
            query_vector=emb,
            limit=5
        )
        print("Qdrant találatok:", results)
    except Exception as e:
        print("Hiba a Qdrant keresésénél:", e)
        return jsonify({"reply": "Hiba történt a Qdrant keresés során."}), 500

    context = "\n".join([
        (
            f"Eszköz: {hit.payload.get('Megnevezés', 'N/A')}, "
            f"Telephely: {hit.payload.get('Telephely', 'N/A')}, "
            f"Eszközszám: {hit.payload.get('Eszköz', 'N/A')}, "
            f"Mennyiség: {hit.payload.get('Mennyiség', 'N/A')}, "
            f"Beszerzési érték: {hit.payload.get('Besz. ért', 'N/A')}, "
            f"Leltárszám: {hit.payload.get('Leltárszám', 'N/A')}"
        )
        for hit in results
    ])

    messages = get_limited_history() + [
        {"role": "user", "content": f"{user_input}\n\nKontextus:\n{context}"}
    ]

    try:
        # GPT válasz lekérése
        response = client.responses.create(
            model="gpt-4o-mini",
            messages=messages
        )
        answer = response.output_text
        print("AI válasz:", answer)
    except Exception as e:
        print("Hiba az AI válasznál:", e)
        return jsonify({"reply": "Hiba történt az AI hívás során. Valószínűleg elfogyott a quota vagy hibás az API kulcs."}), 500

    # Chat history frissítése
    chat_history.append({"role": "user", "content": user_input})
    chat_history.append({"role": "assistant", "content": answer})

    return jsonify({"reply": answer})


if __name__ == "__main__":
    app.run(debug=True)
