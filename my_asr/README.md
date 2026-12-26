# my_asr

`my_asr` je prototyp ASR API s dlouho běžícími workery. Přijímá audio přes REST API, ukládá úlohy do SQLite/Redis fronty a vrací přepis po zpracování workerem.

## Hlavní části

- `api.py` – HTTP API a vytváření, dotazování a rušení úloh.
- `worker.py` – načítání modelů a zpracování úloh z fronty.
- `asr_pipeline.py` – ASR modely, jejich cache a skládání variant přepisu.
- `llm_refiner.py` – volitelný postprocessing kandidátních přepisů pomocí LLM.
- `db.py`, `job_queue.py`, `enums.py` – databáze, fronta a společné konstanty.
- `deploy/` – systemd jednotky a deployment skripty.
- `tests/` – unit testy; spouštějí se z adresáře `my_asr` příkazem `python -m unittest discover -s tests`.
- `scripts/` – pomocné skripty pro API, Redis a SQLite a demo klient `submit_and_wait.sh` (spouštět z adresáře `scripts`, používají `../.env`); demo nahrávky jsou v `scripts/demo_data/`.

## Diarizace a možnosti požadavku

Požadavek může obsahovat volbu `diarization`. Výchozí hodnota je `true`. Při `diarization=false` se diarizace vůbec neprovádí a výstup neobsahuje mluvčí; tento režim používáme také pro benchmarky ASR.

Volba `num_speakers` udává počet mluvčích pro diarizaci (výchozí `2`, `0` = počet odhadne pyannote).

Diarizace probíhá samostatně přes pyannote (`DIARIZATION_MODEL`, výchozí `pyannote/speaker-diarization-community-1`, vyžaduje pyannote.audio 4.x; gated repozitář na Hugging Face, potřebuje `HF_TOKEN`) a do ASR ani LLM nezasahuje. Telemetrie pyannote je ve službě vypnutá (`PYANNOTE_METRICS_ENABLED=false`). LLM zpřesní text stejně jako bez diarizace a mluvčí se přiřadí až k výsledku (`diarization.py`): slova Parakeetu dostanou mluvčího podle časového překryvu s úseky z pyannote, finální text LLM se na ně zarovná slovo po slovu a rozdělí se v místech změny mluvčího. Výstup má jeden řádek na promluvu ve tvaru `[SPEAKER_00] text`; mluvčí jsou číslováni v pořadí, v jakém poprvé promluví.

Další volitelné parametry se ukládají do jediného databázového pole `options_json`, aby pro každou novou volbu nebylo nutné přidávat sloupec.

## Cache výsledků

Cache výsledků je řízena proměnnou `USE_CACHE` v prostředí a výchozí hodnota je
`false`. API po přijetí každého validního audia vždy spočítá a uloží jeho
SHA-256 otisk. Při `USE_CACHE=true` se podle něj vyhledá dokončený výsledek
se stejným obsahem a stejnými volbami v `options_json`.
Při zásahu cache vznikne
nový job rovnou ve stavu `completed`, s příznakem `cache_hit=true`, a worker ani
LLM se znovu nespouští.

Endpoint `/stats` vždy vrací také `cache_hits` a `cache_hit_rate`. Počet zásahů
se eviduje i při pozdějším vypnutí cache; v takovém případě se pouze nevytvářejí
nové zásahy.

Pro benchmarky a porovnávání změn pipeline má zůstat cache vypnutá:

```dotenv
USE_CACHE=false
```

Cache neřeší souběžně přijaté identické uploady; pokud dorazí
ve stejný okamžik, mohou být oba ještě před dokončením prvního výsledku zařazeny
do fronty.

## Modely a VRAM

Worker načítá modely při startu a sdílí již načtený model mezi úlohami. Aktuální experimentální konfigurace používá Parakeet TDT a Faster-Whisper large-v3, případně třetí variantu Faster-Whisper v režimu `translate`. Součástí využité VRAM je také model `BAAI/bge-m3`, pokud je aktivní metrika SemDist.

Parakeet TDT v3 v aktuálním použití nepřijímá explicitní jazykový parametr; spoléhá se na automatickou detekci. Faster-Whisper jazyk předává explicitně podle konfigurace.

## Společné VAD úseky (experimentální)

Audio se nejprve rozdělí pomocí Silero VAD na
úseky řeči (každý nejvýše 60 s) a tytéž úseky přepisují oba modely. Sousední
úseky se spojují do celků nejvýše `SHARED_CHUNK_MAX_SEC` (29 s, jedno okno
Whisperu), ne však přes pauzu delší než `SHARED_CHUNK_MAX_GAP_SEC` (2 s). Celky
kratší než `SHARED_CHUNK_MIN_SEC` (5 s) se připojí k bližšímu sousedovi, pokud
je pauza do `SHARED_CHUNK_SHORT_MAX_GAP_SEC` (5 s). Krátké samostatné úseky
vedly u Parakeet k chybné automatické detekci jazyka a u Whisperu k halucinacím.


- Parakeet TDT dostává jednotlivé úseky, nikdy celou nahrávku; VRAM tak neroste
  s délkou audia. Úseky se předávají po skupinách v jednom volání
  `transcribe()`, model je ale zpracovává po `PARAKEET_BATCH_SIZE` kusech.
- Faster-Whisper dostává celé audio a seznam úseků v `clip_timestamps`;
  dekóduje jen tyto úseky, vlastní VAD nepoužije a kontext
  (`condition_on_previous_text`) se přenáší i přes hranice úseků.
- LLM refiner páruje varianty podle úseku, ve kterém vznikly, nikoli podle
  časů slov. Cílovým segmentem pro LLM je úsek; úseky bez přepisu se vynechají.

Režim lze vypnout pro A/B srovnání s původním párováním podle časů slov:

```dotenv
ASR_SHARED_CHUNKS=true          # false = původní chování
PARAKEET_CHUNKS_PER_CALL=32     # úseků v jednom volání transcribe()
PARAKEET_BATCH_SIZE=1           # úseků zpracovaných modelem najednou
SHARED_CHUNK_MAX_SEC=29         # max. délka spojeného úseku
SHARED_CHUNK_MAX_GAP_SEC=2.0    # max. pauza, přes kterou se úseky spojují
SHARED_CHUNK_MIN_SEC=5          # kratší úsek se připojí k sousedovi
SHARED_CHUNK_SHORT_MAX_GAP_SEC=5.0  # max. pauza pro připojení krátkého úseku
```

## LLM refiner

V režimu bez diarizace dostává refiner kandidátní přepisy jednotlivých ASR modelů a výsledný text musí zůstat v cílovém jazyce. Prompt má konzervativní charakter: preferuje existující variantu, při shodě ji přebírá beze změny, nepřidává obsah a zachovává hovorové výrazy. Anglická varianta vzniklá překladem slouží pouze jako pomocný významový hint.

Delší přepis se do LLM posílá postupně v časových oknech. Výchozí nastavení
opravuje nejvýše 180 sekund textu a přidává 60 sekund kontextu před cílovou
částí i za ní. Každé časové okno se navíc podle potřeby rozdělí na dávky
nejvýše 20 cílových segmentů; každá dávka má vlastní kontext ±60 sekund.
Hodnoty lze změnit v `.env` (při nasazení v `deploy/.env-prod`):

```dotenv
LLM_WINDOW_SECONDS=180
LLM_CONTEXT_SECONDS=60
LLM_MAX_TARGET_SEGMENTS=20
```

Každý segment je cílem právě v jednom okně. Sousední segmenty slouží pouze jako
kontext; LLM je nesmí vracet ani měnit. Výstupy se skládají podle globálních ID
segmentů a kontroluje se, zda žádný cílový segment nechybí. Pokud se v cílovém
okně bez diarizace všechny ASR varianty přesně shodují, volání LLM se vynechá.
Pokud LLM vrátí neúplný seznam, refiner zachová platné odpovědi a jednou
zopakuje volání jen pro chybějící cíle se stejným kontextem. Nevalidní JSON
nebo struktura odpovědi vyvolá jedno opakování celého požadavku. Pokud oprava
selže, úloha skončí chybou; přepis se tiše nenahrazuje výstupem ASR modelu.

## Deployment a systemd

Worker se spouští jednotkou `deploy/whisper-worker@.service`. Po instalaci je jednotka na serveru typicky v `/etc/systemd/system/whisper-worker@.service` a instance workeru se spouští například jako `whisper-worker@1.service`.

Výchozí grafická karta má index `0`. U nasazené služby lze `CUDA_VISIBLE_DEVICES` přepsat v `deploy/.env-prod`; při nasazení se tento soubor kopíruje do `/opt/whisper/.env`, který načítá systemd jednotka. Skript `_test_worker.sh` používá také výchozí index `0`; přepsat ho lze například příkazem `CUDA_VISIBLE_DEVICES=1 ./_test_worker.sh`.

### Proxy

Pokud síť vyžaduje HTTP proxy, nastavuje se přímo v systemd šabloně pomocí `HTTP_PROXY`, `HTTPS_PROXY`, případně `FTP_PROXY` a `NO_PROXY`. Pokud proxy není potřebná nebo přestane fungovat, je nutné tyto řádky odstranit nebo zakomentovat. Jinak worker může při startu selhat na `ProxyError` při načítání modelu z Hugging Face.

Po změně jednotky proveď:

```bash
sudo systemctl daemon-reload
sudo systemctl restart whisper-worker@1.service
```

Při více workerech restartuj všechny příslušné instance a ověř jejich stav přes `systemctl status` a logy v `/var/log/whisper/worker-*.log`.

