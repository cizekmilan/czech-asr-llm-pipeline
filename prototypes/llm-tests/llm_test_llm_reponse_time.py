#!/usr/bin/env python3

# author Milan Cizek <cizek.milan@seznam.cz>
# rel. 2026-01-22

import os
import json
from time import perf_counter_ns
from openai import OpenAI
from dotenv import load_dotenv

# --- ENV ---
load_dotenv()

API_URL = os.getenv("LLM_API_BASE_URL")
API_KEY = os.getenv("LLM_API_KEY")
#MODEL   = os.getenv("LLM_MODEL")
#MODEL = "Firworks/Llama-3.3-8B-Instruct-nvfp4"
MODEL = "openai/gpt-oss-20b"
TIMEOUT = int(os.getenv("LLM_TIMEOUT", "60"))

# --- KONTEXT ---
CONTEXT = """
Jsi asistent, který analyzuje přepis hovoru technické podpory se zákazníkem.
Přepis může obsahovat přeřeky, šum, ASR chyby nebo slang.
Tvým úkolem je pouze vyhodnotit, zda je věta smysluplná a srozumitelná.
"""

# --- TESTOVANÁ VĚTA ---
sentence = "Takže já jsem to včera zkoušel zapnout a ono to jako by nic."

# --- CLIENT ---
client = OpenAI(
    base_url=API_URL,
    api_key=API_KEY,
    timeout=TIMEOUT,
)

print(f"Volám model {MODEL} na {API_URL}")

messages = [
    {"role": "system", "content": CONTEXT},
    {
        "role": "user",
        "content": f"""
Zde je věta v češtině:
"{sentence}"

Vyhodnoť, zda je věta smysluplná (lze jí porozumět).

Vrať výhradně JSON ve tvaru:
{{"meaningful": true}}

Nevysvětluj. Nepřidávej žádný další text.
"""
    }
]

# --- TIMING ---
t_start = perf_counter_ns()

completion = client.chat.completions.create(
    model=MODEL,
    messages=messages,
    temperature=0.0,
#    max_tokens=32
)

t_end = perf_counter_ns()

elapsed_ms = (t_end - t_start) / 1_000_000

# --- OUTPUT ---
msg = completion.choices[0].message

if msg.content is None:
    raise RuntimeError(
        f"Model nevrátil textový výstup "
        f"(finish_reason={completion.choices[0].finish_reason})"
    )

raw = completion.choices[0].message.content.strip()
result = json.loads(raw)

print("Odpověď:", result)
print(f"Latence: {elapsed_ms:.2f} ms")
