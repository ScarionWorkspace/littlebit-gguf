| Modell | Parameter | Größe (MiB) | bpw (ganze Datei) | PPL WikiText-2 | pp512 t/s | tg128 t/s |
|---|---:|---:|---:|---:|---:|---:|
| qwen3-0.6b-IQ1_S | 0.75 B | 247 | 2.76 | 6072.60 | 18151 ± 1166 | 236.9 |
| qwen3-0.6b-IQ2_XXS | 0.75 B | 268 | 2.99 | 994.36 | 17659 ± 813 | 290.4 |
| qwen3-0.6b-Q2_K | 0.75 B | 331 | 3.70 | 42.06 | 11634 ± 482 | 257.4 |
| qwen3-0.6b-Q4_K_M | 0.75 B | 462 | 5.15 | 21.88 | 16106 ± 558 | 270.0 |
| qwen3-0.6b-Q8_0 | 0.75 B | 767 | 8.57 | 20.90 | 18756 ± 4015 | 265.6 |
| qwen3-4b-IQ2_XXS | 4.02 B | 1189 | 2.48 | 27.00 | 5308 ± 675 | 169.2 |
| qwen3-1.7b-Q4_K_M | 2.03 B | 1223 | 5.05 | 16.90 | 7762 ± 2679 | 241.2 |
| littlebit-qwen3-8b-0.55bpw-lnone-Q2_K | 8.19 B | 1225 | 1.25 | 24.70 | 2592 ± 374 | 88.3 |
| littlebit-qwen3-8b-0.55bpw-lnone-Q4_K_M | 8.19 B | 1364 | 1.40 | 24.58 | 1836 ± 57 | 69.2 |
| qwen3-4b-Q2_K | 4.02 B | 1592 | 3.32 | 16.25 | 3986 ± 416 | 169.9 |
| qwen3-4b-Q3_K_S | 4.02 B | 1800 | 3.75 | 15.75 | 5669 ± 658 | 182.0 |
| littlebit-qwen3-14b-init-0.55-noitq-Q2_K | 14.77 B | 1872 | 1.06 | n/a (untrainiertes Init: nur Größe/Geschwindigkeit) | 2262 ± 314 | 96.3 fusioniert / 66.4 ungefusioniert |
| qwen3-8b-IQ1_S | 8.19 B | 2018 | 2.07 | 32.63 | 4067 ± 605 | 154.5 |
| littlebit-qwen3-14b-init-0.55-noitq-Q4_K_M | 14.77 B | 2046 | 1.16 | n/a (untrainiertes Init: nur Größe/Geschwindigkeit) | 2253 ± 370 | 96.5 fusioniert / 65.5 ungefusioniert |
| qwen3-1.7b-Q8_0 | 2.03 B | 2065 | 8.52 | 16.65 | 11295 ± 2390 | 204.1 |
| qwen3-8b-TQ1_0 | 8.19 B | 2225 | 2.28 | 7.284e+06 (16/146 Fenster) | – | – |
| qwen3-8b-IQ2_XXS | 8.19 B | 2375 | 2.43 | 14.52 | 4543 ± 817 | 132.5 |
| qwen3-4b-Q4_K_M | 4.02 B | 2382 | 4.97 | 14.21 | 5697 ± 974 | 149.7 |
| qwen3-8b-Q2_K | 8.19 B | 3130 | 3.21 | 10.84 | 2452 ± 75 | 129.5 |
| littlebit-qwen3-32b-init-0.55-noitq-Q2_K | 32.76 B | 3157 | 0.81 | n/a (untrainiertes Init: nur Größe/Geschwindigkeit) | 1178 ± 22 | 53.3 fusioniert / 38.1 ungefusioniert |
| littlebit-qwen3-32b-init-0.55-noitq-Q4_K_M | 32.76 B | 3331 | 0.85 | n/a (untrainiertes Init: nur Größe/Geschwindigkeit) | 1146 ± 46 | 53.2 fusioniert / 38.5 ungefusioniert |
| littlebit-qwen3-14b-init-0.55-noitq-f16 | 14.77 B | 3987 | 2.26 | n/a (untrainiertes Init: nur Größe/Geschwindigkeit) | 2291 ± 348 | 84.8 fusioniert / 60.1 ungefusioniert |
| qwen3-8b-Q4_K_M | 8.19 B | 4795 | 4.91 | 9.82 | 4255 ± 507 | 102.4 |
| littlebit-qwen3-32b-init-0.55-noitq-f16 | 32.76 B | 5273 | 1.35 | n/a (untrainiertes Init: nur Größe/Geschwindigkeit) | 1174 ± 26 | 49.6 fusioniert / 36.2 ungefusioniert |
| qwen3-8b-Q8_0 | 8.19 B | 8306 | 8.51 | 9.74 | 4611 ± 872 | 68.9 |
| qwen3-32b-Q4_K_M | 32.76 B | 18847 | 4.83 | 7.65 | – | – |

Zeilen `*-init-*`: untrainierte LittleBit-Inits (Phase 5), nur Größe und Geschwindigkeit, keine PPL. Ihre Geschwindigkeit stammt aus `results/llamacpp/llama-bench_hip_phase5-*.json` (eigener Lauf mit den Baselines gleicher Größe, pp512 mit Fusion im Standard); die übrigen Zeilen aus `results/baselines/llama-bench_hip*.json`. Läufe aus verschiedenen Sitzungen sind nur grob vergleichbar.
