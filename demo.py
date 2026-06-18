import os
import time

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer

# 1) Datos de ejemplo
frases = [
    "El gato duerme en el sofá",
    "Python es un lenguaje de programación",
    "Los perros son animales muy leales",
    "Una base de datos vectorial almacena embeddings",
]

# 2) Modelo local -> convierte texto en vectores (embeddings)
modelo = SentenceTransformer("all-MiniLM-L6-v2")
vectores = modelo.encode(frases)
dim = vectores.shape[1]
print(f"Generados {len(frases)} embeddings de dimensión {dim}")

# 3) Conexión a Qdrant (esperando a que esté listo)
client = QdrantClient(host=os.getenv("QDRANT_HOST", "localhost"), port=6333)
for _ in range(10):
    try:
        client.get_collections()
        break
    except Exception:
        time.sleep(1)

# 4) Crear la colección (define dimensión y métrica de distancia)
if client.collection_exists("demo"):
    client.delete_collection("demo")
client.create_collection(
    "demo",
    vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
)

# 5) Insertar los embeddings (con su texto como metadato/payload)
client.upsert(
    "demo",
    points=[
        PointStruct(id=i, vector=v.tolist(), payload={"texto": frases[i]})
        for i, v in enumerate(vectores)
    ],
)
print("Embeddings insertados en Qdrant ✅")

# 6) Búsqueda por similitud semántica
consulta = "¿Qué guarda una base de datos vectorial?"
vec = modelo.encode(consulta).tolist()
resultados = client.query_points("demo", query=vec, limit=2).points
print(f"\nConsulta: {consulta}")
for r in resultados:
    print(f"  {r.score:.3f}  ->  {r.payload['texto']}")
