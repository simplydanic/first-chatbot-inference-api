import pickle
import numpy as np
from sentence_transformers import SentenceTransformer


model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


with open(
    "embeddings/neuro_knowledge.pkl",
    "rb"
) as f:
    data = pickle.load(f)


documents = data["documents"]
embeddings = data["embeddings"]


def retrieve_information(query, amount=2):

    query_embedding = model.encode(
        query
    )

    similarities = np.dot(
        embeddings,
        query_embedding
    )

    best_indexes = np.argsort(
        similarities
    )[-amount:][::-1]


    results = []

    for index in best_indexes:
        results.append(
            documents[index]["text"]
        )

    return "\n\n".join(results)