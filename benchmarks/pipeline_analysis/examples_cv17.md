# Ukázky výběru LLM na CV17 (normalizovaný text)

Vygenerováno skriptem `analyze_cv17.py`. Varianty = samostatné běhy modelů z benchmarku (viz poznámka ve skriptu). Věty do 14 slov.

| Kategorie | Počet vzorků |
|---|---|
| A – LLM převzal správnou variantu Whispera místo chybné varianty Parakeetu | 479 |
| B – obě varianty chybné, výsledný přepis bez chyby | 365 |
| C – jedna varianta bez chyby, výsledný přepis chybný (horší volba) | 438 |
| D – výsledný přepis horší než obě varianty | 46 |

## A – LLM převzal správnou variantu Whispera místo chybné varianty Parakeetu

`cs_test_0/common_voice_cs_36892887.mp3`

| | text | chyb |
|---|---|---|
| Reference | ano |  |
| Parakeet |  | 1 |
| Whisper | ano | 0 |
| Pipeline | ano | 0 |

`cs_test_0/common_voice_cs_36770628.mp3`

| | text | chyb |
|---|---|---|
| Reference | ne |  |
| Parakeet | yeah | 1 |
| Whisper | ne | 0 |
| Pipeline | ne | 0 |

`cs_test_0/common_voice_cs_20483622.mp3`

| | text | chyb |
|---|---|---|
| Reference | aktivita nemá žádná významná rizika |  |
| Parakeet | aktivita nemá žiadna významná rizika | 1 |
| Whisper | aktivita nemá žádná významná rizika | 0 |
| Pipeline | aktivita nemá žádná významná rizika | 0 |

`cs_test_0/common_voice_cs_22219678.mp3`

| | text | chyb |
|---|---|---|
| Reference | to má dva důvody |  |
| Parakeet | to máva důvody | 2 |
| Whisper | to má dva důvody | 0 |
| Pipeline | to má dva důvody | 0 |

`cs_test_0/common_voice_cs_22381061.mp3`

| | text | chyb |
|---|---|---|
| Reference | označení se skládá se z písmen a číslic |  |
| Parakeet | označení se skládal se spísmen a číslic | 3 |
| Whisper | označení se skládá se z písmen a číslic | 0 |
| Pipeline | označení se skládá se z písmen a číslic | 0 |

`cs_test_0/common_voice_cs_20486887.mp3`

| | text | chyb |
|---|---|---|
| Reference | vystudoval jsem plzeňskou univerzitu |  |
| Parakeet | vystudoval již sem plzeňskou univerzitu | 2 |
| Whisper | vystudoval jsem plzeňskou univerzitu | 0 |
| Pipeline | vystudoval jsem plzeňskou univerzitu | 0 |

`cs_test_0/common_voice_cs_23819314.mp3`

| | text | chyb |
|---|---|---|
| Reference | ze staveb se dnes již nic nedochovalo |  |
| Parakeet | zestave přednes již nic nedochovalo | 4 |
| Whisper | ze staveb se dnes již nic nedochovalo | 0 |
| Pipeline | ze staveb se dnes již nic nedochovalo | 0 |

`cs_test_0/common_voice_cs_22705406.mp3`

| | text | chyb |
|---|---|---|
| Reference | velká část vrcholu je pokrytá lesním porostem |  |
| Parakeet | velká část vrcholu je pokrytá lesním podostem | 1 |
| Whisper | velká část vrcholu je pokrytá lesním porostem | 0 |
| Pipeline | velká část vrcholu je pokrytá lesním porostem | 0 |

## B – obě varianty chybné, výsledný přepis bez chyby

`cs_test_0/common_voice_cs_20485786.mp3`

| | text | chyb |
|---|---|---|
| Reference | a nevíme kdo to byl |  |
| Parakeet | an anime dot available | 5 |
| Whisper | a nyní mám do toho | 4 |
| Pipeline | a nevíme kdo to byl | 0 |

`cs_test_0/common_voice_cs_22646300.mp3`

| | text | chyb |
|---|---|---|
| Reference | je vyvíjen ve snaze dosáhnout maximální rychlosti a jednoduchosti |  |
| Parakeet | je vyvíjen ve snaze dosáhnout v maximální rychlosti a jednoduchosti | 1 |
| Whisper | je vyvíjen ve snaze dosáhnout v maximální rychlosti a jednoduchosti | 1 |
| Pipeline | je vyvíjen ve snaze dosáhnout maximální rychlosti a jednoduchosti | 0 |

`cs_test_0/common_voice_cs_23819313.mp3`

| | text | chyb |
|---|---|---|
| Reference | severní atlantik patří z klimatického hlediska k mírnější zóně západních větrů |  |
| Parakeet | severní atlantik patří z klimatického hlediska k mírnější zóně západních větru | 1 |
| Whisper | severní atlantik patří z klimatického hlediska k měrnější zóně západních větrů | 1 |
| Pipeline | severní atlantik patří z klimatického hlediska k mírnější zóně západních větrů | 0 |

`cs_test_0/common_voice_cs_23819315.mp3`

| | text | chyb |
|---|---|---|
| Reference | některé druhy jsou používány v místní medicíně |  |
| Parakeet | některé druhy jsou používany w mistní medycynie | 4 |
| Whisper | některé druhé jsou používány v místní medicíně | 1 |
| Pipeline | některé druhy jsou používány v místní medicíně | 0 |

`cs_test_0/common_voice_cs_21523230.mp3`

| | text | chyb |
|---|---|---|
| Reference | to ovšem nebyla jediná tamní absurdita |  |
| Parakeet | to ovš nebyla jediná tamní absurdita | 1 |
| Whisper | to všem nebyla jediná tamní absurdita | 1 |
| Pipeline | to ovšem nebyla jediná tamní absurdita | 0 |

`cs_test_0/common_voice_cs_22766054.mp3`

| | text | chyb |
|---|---|---|
| Reference | vzhledem ke značné devastaci objektu není možno jasně určit etapy výstavby hradu |  |
| Parakeet | vzhledem ke značné devastaci objektu není možno jasně určit etapy výstav vyhradu | 2 |
| Whisper | vzhledem ke značné devastaci objektů není možno jasně určit etapy výstavby hradu | 1 |
| Pipeline | vzhledem ke značné devastaci objektu není možno jasně určit etapy výstavby hradu | 0 |

`cs_test_0/common_voice_cs_20455943.mp3`

| | text | chyb |
|---|---|---|
| Reference | jak že si to vlastně představoval |  |
| Parakeet | jakże si to vlastně představoval | 2 |
| Whisper | jakže si to vlastně představoval | 2 |
| Pipeline | jak že si to vlastně představoval | 0 |

`cs_test_0/common_voice_cs_20484509.mp3`

| | text | chyb |
|---|---|---|
| Reference | seznam produktů je důležitý ze dvou důvodů |  |
| Parakeet | cestam produktů je důležitý za home to vod | 5 |
| Whisper | trzdan produktů je důležitý ze dvou důvodů | 1 |
| Pipeline | seznam produktů je důležitý ze dvou důvodů | 0 |

## C – jedna varianta bez chyby, výsledný přepis chybný (horší volba)

`cs_test_0/common_voice_cs_38090599.mp3`

| | text | chyb |
|---|---|---|
| Reference | jedna |  |
| Parakeet | you can know | 3 |
| Whisper | jedna | 0 |
| Pipeline | jediná | 1 |

`cs_test_0/common_voice_cs_38090601.mp3`

| | text | chyb |
|---|---|---|
| Reference | pět |  |
| Parakeet | pět | 0 |
| Whisper | je | 1 |
| Pipeline | děkuji | 1 |

`cs_test_0/common_voice_cs_36984379.mp3`

| | text | chyb |
|---|---|---|
| Reference | osm |  |
| Parakeet | osm | 0 |
| Whisper | a slyším | 2 |
| Pipeline | a slyším | 2 |

`cs_test_0/common_voice_cs_22646292.mp3`

| | text | chyb |
|---|---|---|
| Reference | poté vtéká do černomořské nížiny |  |
| Parakeet | poté vtéká do černomořské nížiny | 0 |
| Whisper | poté vtéká do černomorské nížiny | 1 |
| Pipeline | poté vtéká do černomorské nížiny | 1 |

`cs_test_0/common_voice_cs_22646297.mp3`

| | text | chyb |
|---|---|---|
| Reference | průmysl a železniční doprava neexistují |  |
| Parakeet | průmyslová železniční doprava neexistuje | 3 |
| Whisper | průmysl a železniční doprava neexistují | 0 |
| Pipeline | průmyslová železniční doprava neexistuje | 3 |

`cs_test_0/common_voice_cs_21740252.mp3`

| | text | chyb |
|---|---|---|
| Reference | co chcete |  |
| Parakeet | to chce to | 3 |
| Whisper | co chcete | 0 |
| Pipeline | to chce tak | 3 |

`cs_test_0/common_voice_cs_20478061.mp3`

| | text | chyb |
|---|---|---|
| Reference | za nimi jely vozy s věcmi |  |
| Parakeet | za nimi jely vozy s věcmi | 0 |
| Whisper | za nimi jeli vozy s věcmi | 1 |
| Pipeline | za nimi jeli vozy s věcmi | 1 |

`cs_test_0/common_voice_cs_20478065.mp3`

| | text | chyb |
|---|---|---|
| Reference | no jo je to šprcka |  |
| Parakeet | no jo je to šprcká | 1 |
| Whisper | no jo je to šprcka | 0 |
| Pipeline | no jo je to šprcá | 1 |

## D – výsledný přepis horší než obě varianty

`cs_test_0/common_voice_cs_20963393.mp3`

| | text | chyb |
|---|---|---|
| Reference | před pár lety jako demonstrační aplikaci detekce obličeje |  |
| Parakeet | před pár lety je po demonstrační aplikaci detekce obličeje | 2 |
| Whisper | před pár lety jako demonstrační aplikaci detekce obličejí | 1 |
| Pipeline | představte si demonstrační aplikaci detekce obličeje | 4 |

`cs_test_0/common_voice_cs_21740250.mp3`

| | text | chyb |
|---|---|---|
| Reference | poté co někoho zabiju |  |
| Parakeet | potelca nie kwodami | 4 |
| Whisper | otevření k hodině | 4 |
| Pipeline | udaří se někomu tam jen | 5 |

`cs_test_0/common_voice_cs_21523233.mp3`

| | text | chyb |
|---|---|---|
| Reference | oukej rakovina varlat je tvoje |  |
| Parakeet | oukej rakovina vrla ty tvoje | 2 |
| Whisper | ok rakovina vrlet je tvoje | 2 |
| Pipeline | ok rakovina vrleti tvoje | 3 |

`cs_test_0/common_voice_cs_22093799.mp3`

| | text | chyb |
|---|---|---|
| Reference | ale vzala jsem si strašné moc xanaxů |  |
| Parakeet | ale vzala sem si strašné moc kxanaxu | 2 |
| Whisper | ale vzala jsem si strašné moc xanaxu | 1 |
| Pipeline | ale vzala jsem si strašně moc k sanaxu | 3 |

`cs_test_0/common_voice_cs_22379391.mp3`

| | text | chyb |
|---|---|---|
| Reference | boj je tentýž |  |
| Parakeet | boje je ten týž | 3 |
| Whisper | boje je tentýž | 1 |
| Pipeline | bojí se ten týž | 4 |

`cs_test_0/common_voice_cs_20484525.mp3`

| | text | chyb |
|---|---|---|
| Reference | domluvíme se podle toho kolik vás dohromady na opakované obhajoby bude |  |
| Parakeet | domluvíme se podle toho kolik vás dohromady naopakované obhajobit bude | 3 |
| Whisper | domluvíme se podle toho kolik vás dohromady naopakované obhajovit bude | 3 |
| Pipeline | domluvíme se podle toho kolik vás dohromady bude obhajovat | 4 |

`cs_test_0/common_voice_cs_20678626.mp3`

| | text | chyb |
|---|---|---|
| Reference | aspoň že v pondělí nemusím učit |  |
| Parakeet | sponge v pondělinom si indučí | 5 |
| Whisper | sponžek po dělinu musím učit | 5 |
| Pipeline | sponě poně vy nám všichniči | 6 |

`cs_test_0/common_voice_cs_20678629.mp3`

| | text | chyb |
|---|---|---|
| Reference | žert a šprým opanovaly zanedlouho pole hovoru úplně |  |
| Parakeet | žeb až prým opanovaly zamedouho pole hovoru úplně | 4 |
| Whisper | žep a šprým opanovali zanedlouho pole a vodu úplně | 4 |
| Pipeline | že až přímo opanovali za nedlouho pole a vodu úplně | 8 |
