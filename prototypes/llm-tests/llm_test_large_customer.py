#!/usr/bin/env python3

import os
import json
from dotenv import load_dotenv
from openai import OpenAI
import tiktoken
import time
import unicodedata

load_dotenv()

LLM_API_BASE_URL = os.getenv("LLM_API_BASE_URL")
LLM_API_KEY = os.getenv("LLM_API_KEY")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-oss-120b")
LLM_TIMEOUT = int(os.getenv("LLM_TIMEOUT", "120"))

#JSON_FILE = "data.json"
JSON_FILE = "data_mini.json"


if not LLM_API_BASE_URL or not LLM_API_KEY:
    raise RuntimeError("Missing LLM configuration in .env")


def create_client() -> OpenAI:
    return OpenAI(
        base_url=LLM_API_BASE_URL,
        api_key=LLM_API_KEY,
        timeout=LLM_TIMEOUT,
    )

def estimate_tokens(text: str) -> int:
    enc = tiktoken.get_encoding("cl100k_base")
    return len(enc.encode(text))


def load_json(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def normalize_text(text: str) -> str:
    # normalizace unicode (sjednocení znaků)
    text = unicodedata.normalize("NFKC", text)

    # problematické mezery → normální mezera
    text = (
        text
        .replace("\u202f", " ")  # narrow no-break space
        .replace("\u00a0", " ")  # nbsp
        .replace("\u2009", " ")  # thin space
        # pomlčky → normální "-"
        .replace("\u2013", "-")  # en dash
        .replace("\u2014", "-")  # em dash
        .replace("\u2011", "-")  # non-breaking hyphen
    )

    return text



def main():
    json_text = load_json(JSON_FILE)
    file_size_kb = os.path.getsize(JSON_FILE) / 1024

    questions = [
        # đź”Ą MUST HAVE
        "Kolik telefonních hovorů zákazník měl a kdy byl poslední?",
        "O čem byl poslední telefonní hovor?",
        "Jaké problémy zákazník nejčastěji řešil?",
        "Kolik servisních zásahů proběhlo?",

        # đź§  BEST
        "Má zákazník opakující se problém? Pokud ano, jaký?",
        "Shrň historii zákazníka do několika vět.",
        "Je zákazník v riziku (např. odchod, nespokojenost)?",

        # 😈 HARD MODE
        "Kolik servisních zásahů proběhlo po posledním telefonním hovoru?",
        "Jaký byl časový odstup mezi jednotlivými problémy?",
        "Najdi poslední servis a řekni, zda následoval další problém.",
    ]

    client = create_client()

    print("---- INFO ----")
    print(f"Soubor: {JSON_FILE}")
    print(f"Velikost: {file_size_kb:.2f} KB")
    print(f"Model: {LLM_MODEL}")
    print("--------------\n")

    for i, question in enumerate(questions, start=1):
        prompt = f"""
Máš k dispozici data o zákazníkovi ve formátu JSON.

Tvůj úkol:
- odpověz na otázku na základě dat
- pokud informace není dostupná, řekni to jasně
- odpovídej stručně a věcně

Otázka:
{question}

Data:
{json_text}
"""

        token_estimate = estimate_tokens(prompt)

        print(f"\n=== DOTAZ {i} ===")
        print(f"Otázka: {question}")
        print(f"Odhad tokenů: {token_estimate}")

        start = time.perf_counter()

        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": "Jsi analytický asistent pracující s daty o zákaznících.\n"
                               "Odpovídej pouze na základě dat.\n"
                               "Nevymýšlej si.\n"
                               "Pokud odpověď nelze zjistit, napiš 'Nelze určit'.\n"
                               "Odpovídej v českém jazyce."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.1,
        )

        end = time.perf_counter()
        duration = end - start

        answer = response.choices[0].message.content
        if not answer:
            answer = "model poslal prázdnou odpověď -> None"
        else:
            answer = normalize_text(answer)

        print(f"Čas: {duration:.3f}s")
        print("\nOdpověď:")
        print(answer)
        print("\n-----------------------------")


if __name__ == "__main__":
    main()
