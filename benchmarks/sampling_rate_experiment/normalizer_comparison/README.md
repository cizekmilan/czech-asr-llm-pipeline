# Porovnání normalizérů

Tento diagnostický projekt vznikl při hledání příčiny rozdílných výsledků WER.
Porovnával jsem Whisperův `BasicTextNormalizer` s vlastním normalizérem
`custom_normalize_text`, založeným na normalizaci Unicode NFKC, převodu na malá
písmena a odstranění interpunkce.

## Průběh a výsledek

Nejprve byl celý experiment spuštěn s `BasicTextNormalizer`. Poté byla tato
část v experimentálním skriptu zakomentována a stejný experiment byl spuštěn
s vlastním normalizérem. Oba běhy na modelu Whisper large-v3, čeština Common
Voice 17, testovací split a 9 067 vzorků. Testovaly se současně podmínky 16 kHz,
převzorkování 8 -> 16 kHz, low-pass 4 kHz a telefonní pásmo 300-3400 Hz.

Výsledné JSONL soubory i souhrny byly totožné. Normalizéry tedy na použitém
českém datasetu vedly ke stejným hodnotám WER i CER a normalizace nebyla
příčinou rozdílných výsledků.

Příčina rozdílu byla následně nalezena ve verzi knihovny `transformers`:
verze 4.x a 5.x dávaly při stejném experimentu odlišné výsledky.

## Archiv

Adresář `wer_experiment_archive/` obsahuje skript, runner a výsledky obou běhů:

- `wer_experiment_260620_2312_BasicTextNormalizer/`
- `wer_experiment_260621_0113_custom_normalize_text/`

## Rychlá kontrola

Soubor `compare_normalizers.py` porovnává oba normalizéry na malé množině dat:

```bash
python3 compare_normalizers.py
```
