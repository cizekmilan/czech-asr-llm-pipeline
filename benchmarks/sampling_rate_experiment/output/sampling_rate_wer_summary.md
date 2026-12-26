| Varianta | SR pro ASR | Úprava signálu | WER | CER | Změna WER | Změna CER |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline 16k | 16 kHz | original audio resampled to 16 kHz | 10.06 % | 3.71 % | 0.00 % | 0.00 % |
| 8k -> 16k | 16 kHz | 16 kHz -> 8 kHz -> 16 kHz | 11.65 % | 4.42 % | +1.60 % | +0.71 % |
| Low-pass 4 kHz | 16 kHz | 16 kHz, frequencies above about 4 kHz removed | 11.38 % | 4.20 % | +1.33 % | +0.49 % |
| Telephone narrowband | 16 kHz | 16 kHz, band-pass about 300-3400 Hz | 13.44 % | 4.79 % | +3.38 % | +1.07 % |
