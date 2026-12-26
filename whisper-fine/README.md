# Fine-tuning Whisperu


## Konfigurace a přístupové údaje

Soubor `.env` obsahuje lokální konfiguraci, například `MODELS_DIR`.
Hodnota `HF_TOKEN` patří do společného souboru `api_keys.sh` o úroveň výše
než kořen repozitáře; na stroji whisper je to `DP2026/api_keys.sh`.

Instalační skripty a spouštěče tréninku, evaluace, Optuny a statistik Common Voice
načtou tento soubor stejným způsobem jako benchmarky; pokud neexistuje, použijí proměnné prostředí.
Před pokračováním ověří, že je `HF_TOKEN` nastaven, a token exportují pro Python a CLI Hugging Face.
Instalace a převod do CT2 dál používají `MODELS_DIR` z `.env`; Python skripty
si lokální konfiguraci načítají pomocí `load_dotenv()`.

Při přímém spuštění Python skriptu mimo připravený shellový spouštěč načti
`api_keys.sh` a exportuj `HF_TOKEN` do prostředí předem.
