import os
import gradio as gr
from openai import OpenAI
from qdrant_client import QdrantClient

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
client = OpenAI(api_key=OPENAI_API_KEY)
qdrant = QdrantClient(url="http://localhost:6333")

def chat_with_qdrant(user_input):
    emb = client.embeddings.create(
        model="text-embedding-3-small",
        input=user_input
    ).data[0].embedding

    results = qdrant.search(
        collection_name="docs",
        query_vector=emb,
        limit=3
    )

    context = "\n".join([
        f"Eszköz: {hit.payload.get('Eszközök megnevezése', 'N/A')}, "
        f"Telephely: {hit.payload.get('Telephely', 'N/A')}, "
        f"Beszerzési érték: {hit.payload.get('Besz. ért', 'N/A')}"
        for hit in results
    ])

    response = client.responses.create(
        model="gpt-5",
        input=f"A következő adatok alapján válaszolj magyarul:\n\n{context}\n\nKérdés: {user_input}"
    )

    return response.output_text

iface = gr.Interface(
    fn=chat_with_qdrant,
    inputs=gr.Textbox(lines=3, placeholder="Írd ide a kérdésed..."),
    outputs=gr.Textbox(label="Válasz"),
    title="InventoryAI",
    description="Írd be a kérdésedet, a rendszer a Qdrant adatbázisból releváns adatokat keres és GPT-5-tel válaszol magyarul."
)

iface.launch()
