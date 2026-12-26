#!/usr/bin/env python3

# author Milan Cizek <cizek.milan@seznam.cz>
# rel. 2025-11-26

import os
from dotenv import load_dotenv
# https://bemade.github.io/openwebui-client/examples/
from openwebui_client import OpenWebUIClient

load_dotenv()

API_URL = os.getenv("LLM_API_BASE_URL")
API_KEY = os.getenv("LLM_API_KEY", "")
MODEL   = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")

print(f"📡 Odesílám dotaz na {API_URL} …")

# vytvoř klienta
# Initialize client
client = OpenWebUIClient(
    api_key=API_KEY,  # Optional if set in environment variable
    base_url=API_URL,
    default_model=MODEL
)

# Basic chat completion
response = client.chat.completions.create(
    model=MODEL,
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hello, hwo are you!"}
    ]
)
print(response.choices[0].message.content)
