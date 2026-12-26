# Úplnost odpovědí LLM podle počtu cílových segmentů (2026-10-24)

## Otázka

Pomůže snížit počet cílových segmentů v jednom volání refineru z 20 na 15 nebo
10, anebo LLM někdy vynechá koncovou položku bez ohledu na velikost dávky?

## Metoda

- Použity byly přesné JSON vstupy prvních LLM oken ze dvou původně neúspěšných
  local audionahrávek (délky 223,7 a 359,2 s). Vstupy jsou v záloze
  `runtime_logs_before_llm_retry_deploy_20261024/worker-1.log`; měly po 20
  cílových segmentech a 10, resp. 15 kontextových segmentech.
- Při limitu 20 šlo o jedno volání s 20 cíli. Limit 15 znamenal dvě volání
  s 15+5 cíli, limit 10 dvě volání s 10+10 cíli. Každé volání obsahovalo
  stejný úplný seznam segmentů původního okna; měnilo se pouze označení
  `scope=target/context`. Tím se izoloval vliv počtu požadovaných výstupních
  položek. Není to přesná simulace zkrácení kontextu v produkčním dělení.
- Každá kombinace audia a limitu se opakovala pětkrát (10 pokusů na limit).
  Pořadí limitů se mezi opakováními střídalo. Volání byla sekvenční.
- Použit byl stejný prompt a parametry jako v nasazeném refineru: model
  `polaris/openai/gpt-oss-120b`, `temperature=0.1`. Vyhodnocovala se první
  odpověď bez aplikačního retry. Okno je neúplné, pokud v libovolné jeho
  dávce chybí alespoň jedno cílové ID.
- Reprodukční skript je `llm_target_count_experiment.py`; jednotlivá volání
  a jejich délky jsou v `llm_target_count_20261024.jsonl`.

## Výsledek

| Limit | Úplná okna | Neúplná okna | Průměrný čas na původní okno | Průměr vstupních tokenů na původní okno |
| ---: | ---: | ---: | ---: | ---: |
| 20 | 6/10 | 4/10 | 13,36 s | 7 229 |
| 15 | 10/10 | 0/10 | 17,18 s | 14 458 |
| 10 | 6/10 | 4/10 | 17,52 s | 14 458 |

Rozpad podle vstupu:

| Audio | Limit 20 | Limit 15 | Limit 10 |
| --- | ---: | ---: | ---: |
| 223,7 s | 4/5 neúplných; chybělo ID 20 | 0/5 | 0/5 |
| 359,2 s | 0/5 | 0/5 | 4/5 neúplných; chybělo ID 10 |

Všech osm neúplných odpovědí bylo parsovatelných jako JSON a mělo
`finish_reason=stop`, nikoli `length`. Selhání tedy nebylo prostým useknutím
odpovědi kvůli dosažení limitu tokenů. V prvním neplatném spuštění experimentu
skript načetl vývojový název modelu a všechna API volání skončila chybou
`NotFoundError`; tato data jsou zvlášť v
`llm_target_count_20261024_invalid_config.jsonl` a nejsou zahrnuta do tabulek.

## Závěr a omezení

Na těchto dvou vstupech limit 15 fungoval nejlépe, avšak chyba **neklesala
monotonně** s počtem cílů: limit 10 také často vynechal poslední položku první
dávky. Nejde tedy o pevnou hranici modelu ve 20 segmentech a menší limit sám o
sobě nezaručuje úplnost. Programová kontrola všech ID a retry chybějících cílů
musí zůstat. Deset opakování na limit nad dvěma vstupy nestačí k obecnému
odhadu četnosti chyb na celém datasetu.

Čas a počet vstupních tokenů při limitech 15 a 10 zde zahrnují opakované
předání **celého** původního kontextu ve dvou voláních; produkční dělení může
mít jiné náklady. Nasazená konfigurace zůstala po experimentu beze změny.
