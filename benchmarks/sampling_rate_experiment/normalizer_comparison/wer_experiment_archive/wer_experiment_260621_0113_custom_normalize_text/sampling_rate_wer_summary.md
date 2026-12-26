| Varianta | SR pro ASR | Úprava signálu | WER | CER | Změna WER | Změna CER |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline 16k | 16 kHz | original audio resampled to 16 kHz | 9.60 % | 2.73 % | 0.00 % | 0.00 % |
| 8k -> 16k | 16 kHz | 16 kHz -> 8 kHz -> 16 kHz | 11.26 % | 3.43 % | +1.66 % | +0.71 % |
| Low-pass 4 kHz | 16 kHz | 16 kHz, frequencies above about 4 kHz removed | 11.74 % | 3.71 % | +2.14 % | +0.98 % |
| Telephone narrowband | 16 kHz | 16 kHz, band-pass about 300-3400 Hz | 13.61 % | 4.48 % | +4.01 % | +1.75 % |
