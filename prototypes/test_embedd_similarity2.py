#!/usr/bin/env python3
"""Porovnává české a anglické věty pomocí vícejazyčných sentence embeddings."""


from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

#MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"  # 384
MODEL_NAME = "BAAI/bge-m3"  # 1024, multilingual cca 100+ jazyků, včetně češtiny

PRINT_EMB_DIMS = 1024   # kolik dimenzí/buněk embeddingu vypsat

# inicializace modelu
model = SentenceTransformer(MODEL_NAME)
print("Embedding dimension:", model.get_sentence_embedding_dimension())


# testovací věty
sentence_cz = (
    "Na jaře se staré listy v bukových lesích rozkládají a vytvářejí bohatou "
    "vrstvu humusu, která poskytuje živiny pro nové rostliny bez nutnosti "
    "zásahu člověka."
)
sentence_en = (
    "In spring, old leaves in beech forests decompose and form a rich layer "
    "of humus that provides nutrients for new plants without the need for "
    "human intervention."
)

sentence_cz = ("Dlouhodobé vystavení člověka vysoké hladině hluku ve městech může vést nejen ke zhoršení sluchu, ale také ke zvýšené hladině stresu, poruchám spánku a celkovému zhoršení kvality života, přičemž tyto dopady často nejsou okamžitě patrné.")
sentence_en = ("Long-term exposure to high noise levels in urban environments can lead not only to hearing impairment, but also to increased stress, sleep disturbances, and an overall decline in quality of life, with many of these effects not being immediately noticeable.")

sentence_cz = ("a person")
sentence_en = ("člověk")

sentence_cz = ("ta kočka")
sentence_en = ("the cat")


# =====================
# BGE prefixy
# =====================
sentences = [
    sentence_cz,
    sentence_en,
]

# výpočet embeddingů
embeddings = model.encode(
    sentences,
    normalize_embeddings=True
)

emb_cz, emb_en = embeddings


# cosine similarity
# < 0.5 → spíš jen tematická podobnost / 0.65 – 0.80 → silná sémantická shoda / 0.80 – 0.90+ → prakticky stejný význam
similarity = cosine_similarity([emb_cz], [emb_en])[0][0]
print(f"\nCosine similarity (CZ vs EN): {similarity:.4f}")


# výpis embeddingů
def print_embedding(name, emb, n):
    print(f"\n{name} – prvních {n} dimenzí embeddingu:")
    for i, val in enumerate(emb[:n]):
        print(f"{i:02d}: {val:+.6f}")

print_embedding("CZ sentence", emb_cz, PRINT_EMB_DIMS)
print_embedding("EN sentence", emb_en, PRINT_EMB_DIMS)
