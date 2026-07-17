import os
import pickle
from sentence_transformers import SentenceTransformer


# Load embedding model
model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


knowledge_folder = "knowledge"

documents = []


# Read all txt files
for file in os.listdir(knowledge_folder):

    if file.endswith(".txt"):

        path = os.path.join(
            knowledge_folder,
            file
        )

        with open(
            path,
            "r",
            encoding="utf-8"
        ) as f:

            text = f.read()

            documents.append(
                {
                    "file": file,
                    "text": text
                }
            )


# Create embeddings
texts = [
    doc["text"]
    for doc in documents
]


embeddings = model.encode(
    texts,
    show_progress_bar=True
)


# Save everything
with open(
    "embeddings/neuro_knowledge.pkl",
    "wb"
) as f:

    pickle.dump(
        {
            "documents": documents,
            "embeddings": embeddings
        },
        f
    )

os.makedirs("embeddings", exist_ok=True)

with open("embeddings/neuro_knowledge.pkl", "wb") as f:
    pickle.dump(
        {
            "documents": documents,
            "embeddings": embeddings
        },
        f
    )
print("NeuroLink knowledge embeddings created!")