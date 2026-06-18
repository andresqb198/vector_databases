# Demo: Vector Database (proceso de embeddings)

Demo mínima para explicar en **menos de 5 minutos** cómo se generan **embeddings**
y se insertan en una **base de datos vectorial** ([Qdrant](https://qdrant.tech/)).

- **Embedding**: representación numérica (un vector) de un texto. Textos con
  significado parecido tienen vectores cercanos.
- **Base vectorial**: almacena esos vectores y permite buscar por *similitud
  semántica* en lugar de por coincidencia exacta de palabras.

## Cómo correr

```bash
docker compose up --build
```

> El primer `--build` descarga `torch` y el modelo `all-MiniLM-L6-v2` (unos
> cientos de MB). Las siguientes ejecuciones arrancan en segundos gracias a la caché.

## Qué mirar

1. **El log del contenedor `app`**, que imprime:
   - cuántos embeddings se generaron y su dimensión (384),
   - confirmación de inserción en Qdrant,
   - el resultado de una búsqueda por similitud.
2. **El dashboard de Qdrant**: http://localhost:6333/dashboard → colección `demo`
   con 4 puntos.

Para limpiar:

```bash
docker compose down
```

## Los 6 pasos (`demo.py`)

1. Frases de ejemplo.
2. El modelo local convierte cada frase en un vector (embedding).
3. Conexión a Qdrant.
4. Se crea la colección (dimensión del vector + métrica de distancia: coseno).
5. Se **insertan** los embeddings, guardando el texto original como metadato.
6. Se consulta con una pregunta nueva: se embebe la pregunta y Qdrant devuelve
   las frases más parecidas semánticamente.

## Stack

- **Qdrant** — base de datos vectorial (vía Docker).
- **sentence-transformers** (`all-MiniLM-L6-v2`) — embeddings locales, sin API key.
- **Python** + **Docker Compose**.
