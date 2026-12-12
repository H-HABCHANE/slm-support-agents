# Banc des moteurs d'inférence

Mêmes 54 prompts (tickets réalistes + contexte RAG), décodage glouton, 200 tokens au plus. Généré par `scripts/bench_inference.py report`.

## Charge

| Moteur | Matériel | Utilisateurs simultanés | Requêtes/s | Tokens/s (total) | Latence p50 (p90) | 1er token p50 | Tokens/s par utilisateur | Mémoire GPU max |
|---|---|---|---|---|---|---|---|---|
| transformers_T4 | Tesla T4, 15360 MiB | 1 | 0.335 | 26.3 | 2.63 s (4.71 s) | 0.054 s | 27.7 | 3321 Mo |
| vllm_T4 | Tesla T4, 15360 MiB | 1 | 0.802 | 63.2 | 1.1 s (1.83 s) | 0.069 s | 66.3 | 12339 Mo |
| vllm_T4 | Tesla T4, 15360 MiB | 4 | 2.869 | 224.4 | 1.17 s (2.04 s) | 0.06 s | 60.0 | 12339 Mo |
| vllm_T4 | Tesla T4, 15360 MiB | 16 | 8.224 | 643.6 | 1.6 s (2.73 s) | 0.088 s | 45.1 | 12359 Mo |
| vllm_T4 | Tesla T4, 15360 MiB | 32 | 11.339 | 894.7 | 2.27 s (3.98 s) | 0.12 s | 31.6 | 12383 Mo |

## Qualité (niveau 1, 54 réponses)

| Moteur | Chiffres tous présents dans la doc | Similarité / fiche de référence | Réponses vides |
|---|---|---|---|
| transformers_T4 | 100.0% | 0.6084 | 0 |
| vllm_T4 | 100.0% | 0.6045 | 0 |

## Accord des textes entre moteurs (réponses identiques au caractère près)

| | transformers_T4 | vllm_T4 |
|---|---|---|
| transformers_T4 | 100% | 85% |
| vllm_T4 | 85% | 100% |
