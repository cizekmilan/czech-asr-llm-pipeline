# E000 – baseline modelů bez tuningu

Společné referenční evaluace originálních Whisper modelů bez fine-tuningu. Výsledky slouží jako baseline pro experimenty 001–008.

## Souhrnná tabulka

| ID | Dataset | Split | Vzorků | Model | WER | CER | WER norm. | CER norm. | Čas běhu |
|---|---|---|---:|---|---:|---:|---:|---:|---:|
| E000-1 | Common Voice 17 | `test` | 9 067 | `openai/whisper-large-v3` | 12,19 % | 3,24 % | 9,61 % | 2,74 % | 10 735 s** |
| E000-2 | Common Voice 17 | `test` | 9 067 | `openai/whisper-small` | 42,48 % | 12,50 % | 39,70 % | 11,80 % | 10 735 s** |
| E000-3 | Common Voice 17 | `test` | 9 067 | `openai/whisper-medium` | 24,23 % | 6,84 % | 21,35 % | 6,24 % | 10 735 s** |
| E000-6 | Common Voice 17 | `validation` | 9 009 | `openai/whisper-small` | 40,09 % | 11,01 % | 37,16 % | 10,23 % | 1 518 s |
| E000-7 | Common Voice 17 | `validation` | 9 009 | `openai/whisper-medium` | 22,85 % | 6,27 % | 20,05 % | 5,65 % | 7 950 s |
| E000-8 | Common Voice 17 | `validation` | 9 009 | `openai/whisper-large-v3` | 11,76 % | 3,06 % | 9,21 % | 2,55 % | 9 415 s |
| E000-4 | ParCzech4Speech | `validation` | 20 428 | `openai/whisper-large-v3` | 16,48 % | 5,83 % | 8,75 % | 4,44 % | 27 545 s** |
| E000-5 | ParCzech4Speech | `validation` | 20 428 | `openai/whisper-small` | 59,93 % | 31,01 % | 51,99 % | 28,84 % | 27 545 s** |


** Čas je celkový čas běhu všech tří modelů; jednotlivé časy modelů log neuvádí. U CV17 trval běh 10 735 s; u ParCzech 27 545 s.

## Interpretace

- CV17 baseline je hodnocena na celém používaném testovacím splitu o 9 067 vzorcích.
- Pro porovnání průběhu trénování je doplněna také CV17 baseline na celém validačním splitu o 9 009 vzorcích pro všechny tři modely.
- ParCzech baseline je hodnocena na celém validačním splitu o 20 428 vzorcích.

- `large-v3` je na obou datasetech výrazně lepší než `small`.
- Tyto výsledky jsou vhodné jako výchozí bod pro porovnání přínosu tuningu na stejném datasetu a splitu.
- Při srovnání používat především normalizovaný WER; raw WER a CER doplňují obraz o vlivu normalizace.

## Dohodnutý evaluační postup

Pro porovnání průběhu fine-tuningu je k dispozici hlavní validační baseline na celém validačním splitu CV17 (9 009 vzorků) pro modely Whisper-small, Whisper-medium a Whisper-large-v3. Baseline se porovnává s validačními WER po jednotlivých epochách. U starších experimentů s omezeným validačním podvýběrem uvádíme jeho velikost u výsledku; samostatné baseline pro tyto podvýběry nedopočítáváme.

CV17 test (9 067 vzorků) zůstává odděleným, nezávislým závěrečným hodnocením. ParCzech používá jako hlavní hodnoticí split validation, protože pro něj nemáme odpovídající samostatný testovací výsledek.

## Zdrojové soubory

- CV17 test: `cv17_test_baseline_small.*`, `cv17_test_baseline_medium.*`, `cv17_test_baseline_large-v3.*`
- CV17 validation: `cv17_validation_baseline_small.*`, `cv17_validation_baseline_medium.*`, `cv17_validation_baseline_large-v3.*`
- ParCzech per-sample reporty:
  - `parczech_validation_baseline_large-v3.*`
  - `parczech_validation_baseline_small.*`

Modely nejsou součástí gitu; jsou uloženy v externím modelovém úložišti.
