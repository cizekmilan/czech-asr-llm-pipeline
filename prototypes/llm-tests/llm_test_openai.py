#!/usr/bin/env python3

# author Milan Cizek <cizek.milan@seznam.cz>
# rel. 2025-11-26

import os
from openai import OpenAI
from dotenv import load_dotenv

# načtení .env
load_dotenv()

API_URL = os.getenv("LLM_API_BASE_URL")      # např. https://example.com/v1
API_KEY = os.getenv("LLM_API_KEY")
MODEL   = os.getenv("LLM_MODEL")
TIMEOUT = int(os.getenv("LLM_TIMEOUT", "60"))

# inicializace klienta
client = OpenAI(
    base_url=API_URL,
    api_key=API_KEY,
    timeout=TIMEOUT,
)

print(f"Odesílám dotaz na {API_URL} …")

try:
    completion = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "user", "content": "Můžeš zjistit z internetu, jaké je teď počasí v Č. Budějovicích? A vymysli mi 10x náhodné delší odstavce."}
        ],
        temperature=0.0,
        top_p=1
    )

    print("Odpověď modelu:\n")
    #print(completion)
    print(completion.choices[0].message.content)

except Exception as e:
    print("\nChyba při volání API:")
    print(e)
