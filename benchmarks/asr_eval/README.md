# ASR Eval Benchmark

Benchmark porovnává lokální ASR modely, inference enginy a cloudové služby nad stejnými daty. Ukládá přepisy, textové metriky a časy zpracování. U lokálních běhů může sledovat také RAM, CPU a GPU VRAM; u vzdálených služeb měří čas API volání.

## Spuštění

Příkazy spouštěj z adresáře `benchmarks/asr_eval`:

```bash
./run.sh --run configs/local_openai_whisper_large_v3.yaml
```

Základní možnosti:

```bash
./run.sh --help
./run.sh --dry-run --no-cloud
./run.sh --run --no-cloud
./run.sh --run "cv17_openai_whisper_*.yaml" --no-cloud
python eval_asr.py --config configs/local_openai_whisper_large_v3.yaml
```

Bez názvu konfigurace projde `run.sh` všechny YAML soubory v `configs/` a spustí ty, pro které ještě není výstup. Při zadání konfigurace nebo vzoru se existující výstup také přeskočí. Pro nový běh stejné konfigurace smaž její výstupní adresář v `output/`. Skript při běžném spuštění ponechává nejnovější dokončený výstup dané konfigurace a starší dokončené kopie odstraňuje.

`--dry-run` vypíše plán, ale `run.sh` i v tomto režimu připraví virtuální prostředí a nainstaluje požadované balíčky. Nejde tedy o režim bez vedlejších účinků. `--no-cloud` vynechá cloudové konfigurace i `starnet_asr_api`. Skript nastavuje `CUDA_VISIBLE_DEVICES=0`; pro jinou kartu uprav hodnotu v `run.sh`.

Konfigurace jsou v `configs/`. Běžné konfigurace zpracují celý dataset. Zakomentované pole `max_samples` slouží ke zkrácení zkušebního běhu.

## Vstupní data a adresáře

Lokální WAVy a referenční přepisy se ukládají do `data/local/raw/`:

```text
data/local/raw/
  record01.wav
  record01_ref.txt
  record02.wav
  record02_ref.txt
```

Ke každému WAVu musí být textový soubor se stejným názvem a příponou `_ref.txt`. Manifest se nepoužívá. Dataset lze doplnit dalšími dvojicemi WAV a reference.

`data/local/converted/` obsahuje odvozené mono soubory se vzorkováním 16 kHz. Jde o znovu vytvořitelnou cache, nikoli o zdrojová data. Výstupy jednotlivých běhů se ukládají do `output/`. Cloudové přepisy a jejich metadata jsou v `data/cloud/<dataset>/<service>/<model>/`.

```text
output/
  YYYYMMDD_HHMMSS_<nazev>/
    config.yaml
    predictions.jsonl
    segments.jsonl
    metrics.json
    metrics.md
    resources.json
    failed.jsonl
```

Cloudový runner vytváří WAV segmenty jen dočasně a po požadavku je odstraní. Surové odpovědi služeb se běžně neukládají.

## Datasety a příprava audia

Benchmark přijímá lokální dataset `local_dir` i Common Voice z Hugging Face. Oba předávají runnerům mono audio se vzorkováním 16 kHz a datovým typem `float32`.

Lokální loader projde `data/local/raw/`, najde WAV soubory a načte odpovídající `*_ref.txt`. Pokud má WAV jiné vzorkování nebo více kanálů, připraví se mono varianta 16 kHz v `data/local/converted/`. Starší odvozený soubor se při změně zdrojového WAVu vytvoří znovu. Lokální modely však výsledek ASR necachují: při každém běhu provedou novou inferenci.

Příklad konfigurace pro Common Voice 17:

```yaml
dataset:
  type: common_voice
  name: cv17
  dataset: fixie-ai/common_voice_17_0
  data_dir: cs
  split: test
  streaming: true
  # max_samples: 20
```

Dataset se načítá přes `datasets.load_dataset`. Při `streaming: true` se vzorky načítají postupně. Audio může být dostupné pouze jako pole v paměti, bez cesty k WAV souboru. Benchmark je proto převzorkuje v paměti pomocí `scipy.signal.resample_poly`; do `data/local/converted/` se nezapisuje. Referenční text se načítá ze sloupce určeného v `text_column`, u Common Voice obvykle ze sloupce `sentence`. Pro názvy výstupů a cache slouží krátké `dataset.name`, například `cv17`.

Dataset určuje původ audia a reference. Runner určuje model nebo inference engine, který audio přepíše. Jednu kombinaci tvoří konfigurace v `configs/`, například Common Voice s `openai_whisper` nebo lokální data s `faster_whisper`.

## Runnery

Dostupné adaptéry zahrnují:

- `openai_whisper` – referenční knihovna OpenAI Whisper,
- `faster_whisper` – Whisper přes CTranslate2,
- `whisper_hf` – Transformers a Hugging Face,
- `whisper_cpp` – externí binárka whisper.cpp,
- `voxtral_local` – lokální Mistral Voxtral přes Transformers,
- `parakeet_tdt` a `parakeet_rnnt` – NVIDIA NeMo Parakeet,
- `canary` – NVIDIA Canary,
- `nemotron_transcribe` – lokální NVIDIA Nemotron-3.5-Transcribe přes Transformers,
- `qwen3_asr` – Qwen3-ASR přes Transformers,
- `qwen3_asr_transformers` – Qwen3-ASR-CS přes nativní multimodální API Transformers,
- `starnet_asr_api` – vlastní ASR služba přes REST API,
- `cloud_*` – Google, OpenAI, Mistral, ElevenLabs a UWebASR; ElevenLabs zahrnuje Scribe v2 a v3.

`nemotron_transcribe` vyžaduje `transformers>=5.22`. Sdílené prostředí instalované pomocí `run.sh` omezuje Transformers na verzi pod 5, proto Nemotron spouštěj v samostatném prostředí s požadovanou verzí.

`qwen3_asr_transformers` vyžaduje `transformers>=5.13`. Protože `run.sh` při každém spuštění obnovuje společné závislosti s verzí pod 5, Qwen konfigurace spouštěj v samostatném prostředí.

## Segmentace

Metoda `fixed` rozdělí audio na stejně dlouhé úseky podle `max_segment_seconds`. Například hodnota 30 vytvoří úseky 0–30 s, 30–60 s a další; poslední může být kratší. Metoda nevyhledává ticho a hranice může připadnout doprostřed slova.

`silero_vad` hledá oblasti řeči pomocí předtrénovaného modelu Silero VAD. Konfigurační parametry `threshold`, `min_speech_duration_ms`, `min_silence_duration_ms` a `speech_pad_ms` řídí citlivost, minimální délku řeči a ticha a okrajové rozšíření segmentu. Příliš dlouhé oblasti se omezí pomocí `max_segment_seconds`. Pro tuto metodu jsou potřeba balíčky `silero-vad` a `torch`.

Cloudové konfigurace používají zpravidla Silero VAD; pevné dělení zůstává dostupné jako kontrolní varianta. `faster_whisper` a cloudové runnery dostávají segmenty připravené benchmarkem. U `openai_whisper` je benchmarková segmentace vypnutá: knihovna dostane celé standardizované audio a dlouhé nahrávky zpracovává vlastními okny.

Predikce jednotlivých segmentů se spojí do jednoho textu a porovnají se s celou referencí. `segment_coverage` udává podíl signálu předaný v segmentech; u pevného dělení se očekává hodnota blízká 1.

## Metriky a časy

Pro každý vzorek i celý běh se ukládají WER, CER, SemDist, RTF, RTFx a pokrytí segmenty. `RTF` je čas zpracování dělený délkou audia; `RTFx` je délka audia dělená časem zpracování.

`total_inference_elapsed_sec` sčítá časy inference nebo API volání a používá se pro RTF/RTFx. `total_benchmark_elapsed_sec` měří skutečnou dobu běhu včetně načtení datasetu, přípravy, ukládání výstupů a čekání mezi vzorky. Čas načítání lokálního souboru se do RTFx nezapočítává.

U `starnet_asr_api` se pro čas zpracování používá `processing_seconds` vrácené serverem; nezahrnuje čekání klienta ve frontě. U ostatních cloudových služeb čas obaluje celé API volání, tedy i síťovou komunikaci a čekání na odpověď. Při použití platné cloudové cache se převezme původní čas API uložený v metadatech.

## Cloudová cache a opakování běhů

Cache je oddělena podle datasetu, služby a modelu:

```text
data/cloud/<dataset>/<service>/<model>/
  transcripts/   přepisy TXT
  metadata/      JSON metadata ke každému přepisu
```

Metadata obsahují mimo jiné službu, model, jazyk, identifikátor vzorku, hranice segmentu, hash WAVu, hash reference a čas API požadavku. Při každém vzorku se kontroluje, zda přepis a metadata odpovídají aktuálnímu vstupu a konfiguraci.

Pokud se změní WAV, reference, služba, model, jazyk nebo hranice segmentu, cache přestane být platná a runner znovu zavolá API. Při změně WAVu se odstraní také staré přepisy a metadata segmentů, které již novému audiu neodpovídají. Změna reference sama nevyžaduje novou konverzi audia, ale vyvolá nové cloudové zpracování. Při platné cache se API nevolá a benchmark z uloženého přepisu znovu vypočítá metriky.

Každý běh vytvoří nový adresář v `output/`. Lokální modely přepočítají přepis při každém spuštění. Pro nový report z cloudového běhu stačí smazat příslušné výstupy; cache zůstane zachována. Chceš-li cloudové API zavolat znovu, smaž adresář cache pro konkrétní kombinaci datasetu, služby a modelu. Smazání celé `data/cloud/` vynutí nové požadavky pro všechny služby a může způsobit další náklady.

Příklady mazání v PowerShellu, spouštěné z adresáře `benchmarks/asr_eval`:

```powershell
Remove-Item .\output\* -Recurse -Force
Remove-Item .\data\cloud\local_starnet\elevenlabs\scribe_v2 -Recurse -Force
```

Obdobně lze smazat konkrétní adresář modelu, například `google/chirp_3` nebo `mistral/voxtral-mini-2602`.

## Výstupy a jejich interpretace

`config.yaml` je kopie použité konfigurace. `predictions.jsonl` obsahuje jeden záznam na úspěšně zpracovaný vzorek: identifikátor, cestu k audiu, délku, referenci, predikci, normalizované texty, metriky, časy a souhrn prostředků. Záznamy se zapisují průběžně. `segments.jsonl` obsahuje hranice, délku, predikci a čas jednotlivých segmentů.

`metrics.json` a `metrics.md` shrnují běh. WER, CER, MER, WIL a WIP se počítají souhrnně přes všechny úspěšné vzorky (corpus-level), nikoli jako průměr hodnot za jednotlivé vzorky. Každý vzorek tak přispívá úměrně počtu slov, u CER znaků ve své referenci. Jednotlivé výsledky jsou v `predictions.jsonl`. `mean_semdist` a `mean_semantic_similarity` jsou naopak průměrem přes vzorky. `metrics.md` se po dokončení vypíše také do konzole.

Soubor `resources.json` obsahuje měření prostředků po vzorcích. U lokálních modelů může zahrnovat špičkovou RAM, CPU a GPU VRAM. Monitor sleduje benchmarkový proces a jeho potomky, takže naměřená VRAM může zahrnovat i další modely načtené v procesu. Pokud se počítá SemDist, v paměti zůstává model `BAAI/bge-m3`; při `device: auto` se použije CUDA, je-li dostupná. Výsledná VRAM proto nemusí odpovídat samotnému ASR modelu.

U `starnet_asr_api` sleduje lokální monitor pouze klienta benchmarku. Neměří prostředky vzdáleného workeru; ty je třeba zjistit na serveru, například přes `/stats` nebo `/metrics`. Stejné nastavení SemDist zachovej při srovnávání lokálních modelů.

`failed.jsonl` obsahuje vzorky, které se nepodařilo zpracovat, a text chyby. Běžná výjimka runneru se zaznamená a benchmark pokračuje. Neúspěšné vzorky nemají predikci ani textové metriky; `sample_count` a metriky zahrnují jen úspěšně dokončené vzorky. Při porovnávání proto kontroluj také `failed_count`. Souhrnná délka audia a RTF/RTFx se rovněž počítají jen z úspěšných vzorků, zatímco celkový čas běhu zahrnuje celý benchmark.

Pád procesu, například při nedostatku GPU paměti, ukončení systémem nebo ručním přerušení, se nemusí objevit v `failed.jsonl`. `predictions.jsonl` pak může obsahovat jen záznamy dokončené před pádem a souhrnné soubory mohou chybět nebo být neúplné.

## Starnet API a LLM refiner

`starnet_asr_api` vrací výsledek serverové pipeline, nikoli nutně výstup jediného ASR modelu. Pipeline může vytvořit více variant, typicky z Parakeetu a Faster-Whisperu, a předat je LLM refineru. Text v `predictions.jsonl` a poli `transcription_text` proto může zahrnovat také konsolidaci modelu LLM.

U dlouhých nahrávek dostává refiner mnoho textu a segmentů. Může části opakovat, vynechat, změnit jejich pořadí nebo doplnit obsah. Vyšší WER tak nemusí vzniknout pouze při akustickém rozpoznávání. Při hodnocení čisté kvality ASR je vhodné porovnat varianty před refinerem, případně uvést, že měření zahrnuje kombinaci ASR a následné konsolidace.

Parakeet zpracovávající dlouhou časovou osu v jednom kuse může narazit na limit GPU paměti. Rozdělení na kratší úseky může špičkovou spotřebu snížit, ale mění počet požadavků a může ovlivnit přepis na hranicích segmentů.

## Dekódování

Základní parametry dekódování jsou nastavené v jednotlivých runnerech a do YAML se přidávají jen při potřebě override. Tam, kde to knihovna podporuje, se používá deterministický přepis: teplota 0, úloha transcribe, čeština a vypnuté náhodné vzorkování.

`openai_whisper` používá také `condition_on_previous_text=False`, `without_timestamps=True` a `beam_size=5`. `faster_whisper` má nastavené `temperature=0`, `beam_size=5`, `condition_on_previous_text=False` a `vad_filter=False`, protože segmentaci zajišťuje benchmark.

Stejné hodnoty parametrů nemusí mít v různých enginech totožný účinek. Parametry se proto nesjednocují za cenu odlišného chování knihoven. Při interpretaci výsledků uváděj runner, model a verze použitých knihoven. Parametry nejsou laděny na testovacím splitu.

## NVIDIA Nemotron-3.5-Transcribe

Konfigurace `configs/cv17_nemotron_transcribe_30b_a4b.yaml` a `configs/local_nemotron_transcribe_30b_a4b.yaml` spouštějí lokální model NVIDIA Nemotron-3.5-Transcribe. Běh na Common Voice 17 zpracoval 9 067 vzorků (WER 0.066, CER 0.022); běh nad vlastním datasetem 183 vzorků (WER 0.759, CER 0.529). Souhrnné výsledky jsou v `output/summary.md` a `output/summary.tsv`.

## ElevenLabs Scribe v3

Konfigurace `configs/local_cloud_elevenlabs_scribe_v3.yaml` používá cloudový runner ElevenLabs nad vlastním datasetem. Zpracovala 183 vzorků bez selhání (WER 0.221, CER 0.139). Výstupy běhu jsou v `output/20261122_235332_local_cloud_elevenlabs_scribe_v3/`; přepisy v nich jsou pro veřejnou verzi redigované.

## Voxtral na Common Voice 17

Pro lokální Voxtral jsou připravené konfigurace `configs/cv17_voxtral_mini.yaml` a `configs/cv17_voxtral_small.yaml`. Runner načítá model z `model_path` pomocí `AutoProcessor` a `VoxtralForConditionalGeneration`. Jazyk je nastaven na češtinu a generování je deterministické.

Voxtral Mini 3B je vhodný pro první test na jedné GPU. Voxtral Small 24B je výrazně náročnější; v plné přesnosti potřebuje přibližně 48 GB VRAM plus režii. Podle dostupného hardwaru může vyžadovat kvantizaci, CPU offload nebo větší GPU.

## whisper.cpp

whisper.cpp se sestavuje jako samostatná binárka. Na stroji s CUDA lze použít například:

```bash
git clone https://github.com/danbev/whisper.cpp.git
cd whisper.cpp
cmake -B build -DGGML_CUDA=1 -DCMAKE_CUDA_ARCHITECTURES="86"
cmake --build build -j --config Release
```

Konfigurace runneru odkazuje na adresář s binárkou a na adresář modelů. Cesty uprav podle umístění instalace:

```yaml
model:
  runner: whisper_cpp
  name: whisper.cpp-large-v3
  model: large-v3
  binary_path: /cesta/k/whisper.cpp/build/bin
  model_path: /cesta/k/whisper.cpp/models
  language: cs
```

Pokud model `ggml-<model>.bin` chybí, runner zavolá skript `models/download-ggml-model.sh`. Benchmark nepotřebuje exportní kroky, například generování CoreML modelu. Pro češtinu se používají vícejazyčné modely jako `base`, `small`, `medium`, `large-v3` nebo `large-v3-turbo`, nikoli varianty s příponou `.en`. GPU se vybírá proměnnou prostředí `CUDA_VISIBLE_DEVICES`; `gpu_device` se do konfigurace nepřidává.

## API klíče

API klíče nepatří do konfigurací ani do repozitáře. `run.sh` načítá volitelný soubor `api_keys.sh` z adresáře nad repozitářem; není-li dostupný, použijí se proměnné prostředí. V `api_keys.sh` lze nastavit `STARNET_ASR_API_KEY`, `OPENAI_API_KEY`, `MISTRAL_API_KEY`, `ELEVENLABS_API_KEY` a `GOOGLE_APPLICATION_CREDENTIALS`. Podrobnosti jsou v kořenovém `README.md`.

Přístup k souboru omez na vlastníka. Z kořenového adresáře repozitáře lze nastavit práva například takto:

```bash
cd ..
chmod 600 api_keys.sh
```
