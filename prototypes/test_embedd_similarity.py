#!/usr/bin/env python3
"""Jednorázově zkouší sémantickou podobnost dotazu a českých vět pomocí sentence embeddings."""


from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Inicializace embedding modelu
#model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")  # 384
model = SentenceTransformer("BAAI/bge-m3")  # 1024

# velikost embeddingu
print(model.get_sentence_embedding_dimension())

# Věty, které chceš porovnávat (libovolně rozšiřuj)
#sentences = [
#    "kočka má 4 nohy",
#    "kočka má vždy 4 nohy, hlavu, ocas, stejně jako psi a další zvířata",
#    "psi mají většinou 4 nohy",
#    "kočka žije na stromě",
#    "auto má 4 kola"
#]

# Dotaz zvlášť
#query = "kolik má kočka nohou?"

sentences = [
    "Na jaře se staré listy v bukových lesích rozkládají a vytvářejí bohatou vrstvu humusu, která pomáhá zadržovat vodu a poskytuje živiny pro nové rostliny, díky čemuž se ekosystém postupně obnovuje bez potřeby zásahu člověka.",
    "Na jaře se staré listy v bukových lesích rozkládají a vytvářejí bohatou vrstvu humusu, která pomáhá zadržovat vodu a poskytuje živiny pro nové rostliny, díky čemuž se ekosystém postupně obnovuje bez potřeby zásahu člověka. Přestože tento proces probíhá přirozeně, může být ovlivněn klimatickými změnami, zvýšeným suchem a intenzivní těžbou dřeva, které narušují koloběh živin, snižují schopnost lesa regenerovat se a vedou k postupné degradaci půdy i biodiverzity."
]

query = "Jak se v bukových lesích vytváří živiny pro nové rostliny a proč není nutný zásah člověka?"

# Embeddingy
sentence_embs = model.encode(sentences)
query_emb = model.encode([query])[0]

# Výpočet similarity
for i, emb in enumerate(sentence_embs):
    sim = cosine_similarity([query_emb], [emb])[0][0]
    print(f"{i+1}. Similarita s větou: {sentences[i]!r} › {sim:.4f}")
