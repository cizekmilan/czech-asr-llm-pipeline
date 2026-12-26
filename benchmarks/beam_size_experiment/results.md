# Výsledky experimentu beam_size (Whisper v pipeline my_asr, vlastní dataset)

Vygenerováno skriptem `compare.py`. A = `20261110_011001_local_starnet_asr_api_beam9`, B = `20261110_032408_local_starnet_asr_api_beam5`, společných nahrávek: 183. Korpusové WER a CER v %, nižší = lepší.

| Běh | WER [%] | CER [%] | SemDist | RTFx | Doba inference [s] |
|---|---|---|---|---|---|
| A `beam9` | 26,03 | 15,87 | 0,0855 | 4,22 | 7370 |
| B `beam5` | 26,08 | 15,96 | 0,0866 | 4,08 | 7631 |

## Párový bootstrap (B − A, 10 000 výběrů, seed 42)

| Metrika | Rozdíl [p. b.] | 95% CI | p |
|---|---|---|---|
| WER | +0,05 | −0,50 až +0,60 | 0,847 |
| CER | +0,09 | −0,46 až +0,65 | 0,750 |
