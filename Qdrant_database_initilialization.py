import os
import pandas as pd
from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, PointStruct

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
client = OpenAI(api_key=OPENAI_API_KEY)
qdrant = QdrantClient(url="http://localhost:6333")

df = pd.read_csv("data.csv", sep=";", encoding="latin2")

collection_name = "docs"

if not qdrant.collection_exists(collection_name):
    qdrant.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=1536, distance="Cosine")
    )
    print(f"Létrehozom a'{collection_name}' kollekciót.")
else:
    print(f"⚠️ A '{collection_name}' kollekció már létezik, adatok frissítése.")

points = []
for i, row in df.iterrows():
    text = f"{row['Eszközök megnevezése']} - {row['Telephely']}"

    emb = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    ).data[0].embedding

    points.append(
        PointStruct(
            id=i,
            vector=emb,
            payload={
                "Eszköz": row["Eszköz"],
                "Alszám": row["Alszám"],
                "Aktiválás dátuma": row["Aktiválás dátuma"],
                "Megnevezés": row["Eszközök megnevezése"],
                "Besz. ért": row["Besz. ért"],
                "kum. ÉCS": row["kum. ÉCS"],
                "K. sz. ért": row["K. sz. ért"],
                "Pénznem": row["Pénznem"],
                "Mennyiség": row["Mennyiség"],
                "Leltárszám": row["Leltárszám"],               
                "Telephely": row["Telephely"]
            }
        )
    )
qdrant.upsert(collection_name=collection_name, points=points)
print(f"✅ {len(points)} rekord feltöltve a '{collection_name}' kollekcióba!")