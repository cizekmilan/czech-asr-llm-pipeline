# Výsledky experimentu s předzpracováním audia (session `preproc_3x_v2`)

Vygenerováno skriptem `analyze.py` z `output/`. Korpusové WER a CER v %, nižší = lepší.

## Tabulka 15 – průměr ± SD tří opakování

| Dataset (n) | Varianta | Běhů | WER [%] | CER [%] | SemDist |
|---|---|---|---|---|---|
| CV17 (1 000) | Pouze konverze | 3 | 5,673 ± 0,186 | 1,717 ± 0,048 | 0,02203 ± 0,00044 |
| CV17 (1 000) | loudnorm | 3 | 5,452 ± 0,041 | 1,617 ± 0,031 | 0,02188 ± 0,00034 |
| CV17 (1 000) | afftdn + loudnorm | 3 | 5,683 ± 0,056 | 1,814 ± 0,020 | 0,02211 ± 0,00058 |
| Vlastní (183) | Pouze konverze | 3 | 25,847 ± 0,108 | 15,793 ± 0,052 | 0,08441 ± 0,00131 |
| Vlastní (183) | loudnorm | 3 | 26,428 ± 0,095 | 16,634 ± 0,108 | 0,08631 ± 0,00081 |
| Vlastní (183) | afftdn + loudnorm | 3 | 26,578 ± 0,164 | 16,633 ± 0,119 | 0,08504 ± 0,00115 |

## Tabulka 16 – párové srovnání se samotnou konverzí (bootstrap 10 000 výběrů, seed 42)

Kladný rozdíl = zhoršení oproti samotné konverzi.

| Dataset (n) | Varianta | p(WER) | Δ WER [p. b.] (95% CI) | p(CER) | Δ CER [p. b.] (95% CI) |
|---|---|---|---|---|---|
| CV17 (1 000) | loudnorm | 0,215 | −0,22 (−0,56 až +0,12) | 0,252 | −0,10 (−0,29 až +0,06) |
| CV17 (1 000) | afftdn + loudnorm | 0,976 | +0,01 (−0,41 až +0,44) | 0,367 | +0,10 (−0,12 až +0,32) |
| Vlastní (183) | loudnorm | 0,012 | +0,58 (+0,12 až +1,05) | < 0,001 | +0,84 (+0,37 až +1,35) |
| Vlastní (183) | afftdn + loudnorm | 0,001 | +0,73 (+0,29 až +1,17) | < 0,001 | +0,84 (+0,37 až +1,33) |

Hodnoty v DP (tab. 16) vznikly dřívějším během bootstrapu s jiným náhodným výběrem; meze intervalů a p se proto mohou lišit v řádu setin, závěry jsou shodné.
