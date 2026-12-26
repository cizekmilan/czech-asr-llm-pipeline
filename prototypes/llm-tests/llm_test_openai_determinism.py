#!/usr/bin/env python3

import os
from openai import OpenAI
from dotenv import load_dotenv
import hashlib
import difflib
import time

load_dotenv()

API_URL = os.getenv("LLM_API_BASE_URL")
API_KEY = os.getenv("LLM_API_KEY")
MODEL   = os.getenv("LLM_MODEL")

N_RUNS = 100

client = OpenAI(
    base_url=API_URL,
    api_key=API_KEY,
)

PROMPT = "Napiš 5 krátkých odstavců o náhodných tématech."

def normalize(text: str) -> str:
    return text.strip()

def hash_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()

def similarity(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b).ratio()

results = []

print(f"Spouštím {N_RUNS} dotazů...")

for i in range(N_RUNS):
    completion = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": PROMPT}],
        temperature=0.0,
        top_p=1,
    )

    text = normalize(completion.choices[0].message.content)
    results.append(text)

    print(f"[{i+1}/{N_RUNS}] hotovo")

# reference
ref = results[0]
ref_hash = hash_text(ref)

same = 0
different = 0

for r in results:
    if hash_text(r) == ref_hash:
        same += 1
    else:
        different += 1

print("\n===== VÝSLEDKY =====")
print(f"Stejné: {same}")
print(f"Různé: {different}")

if different > 0:
    print("\nUkázka rozdílu:\n")
    for r in results:
        if hash_text(r) != ref_hash:
            diff = difflib.unified_diff(
                ref.splitlines(),
                r.splitlines(),
                lineterm=""
            )
            print("\n".join(list(diff)[:50]))
            break
