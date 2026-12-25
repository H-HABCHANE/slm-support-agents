# Agents IA de support client sur petits modèles de langage (SLM) locaux

Système multi-agents qui traite des tickets de support client (texte, PDF, capture d'écran) **entièrement en
local, sans GPU ni API externe** : classification d'intention par un SLM fine-tuné en LoRA, réponse rédigée
par un SLM à partir d'une base de connaissances (RAG), vérification de la fidélité de la réponse par un modèle
NLI, et escalade vers un humain quand l'agent n'est pas sûr de lui.

L'objectif n'est pas seulement de faire fonctionner la chaîne, mais de **mesurer** ce qu'elle vaut :
qualité, coût (latence, mémoire) et souveraineté (aucune donnée ne quitte la machine), et de documenter
honnêtement ses limites.

**Stack** : Python · PyTorch · Hugging Face Transformers · PEFT (LoRA) · LangChain · LangGraph ·
sentence-transformers · DeBERTa-v3 (NLI) · RapidOCR · vLLM · FastAPI · Docker · GitHub Actions · pytest

## Architecture

```
 ticket (texte | PDF | image)
        │
   [ingestion]  pypdf, OCR RapidOCR (ONNX, local)
        │
   [classification]  SLM Qwen2.5-0.5B + LoRA  ou  TF-IDF  →  intention + confiance
        │
   (routage) ── intention réservée aux humains, ou confiance < 0,5 ──────────┐
        │                                                                    │
   [recherche RAG]  LangChain, embeddings all-MiniLM-L6-v2, 11 fiches + 1 PDF │
        │                                                                    │
   [rédaction]  SLM génératif (SmolLM2-360M / Qwen2.5-0.5B / Qwen2.5-1.5B)   │
        │                                                                    │
   [vérification]  chiffres présents dans la doc + NLI DeBERTa-v3            │
        │      └─ rejet : nouvel essai avec consigne (1 max), puis ──────────┤
        │                                                                    ▼
   réponse envoyée                                            [escalade vers un humain]
```

Le graphe est construit avec **LangGraph** (`src/support_agent/graph.py`) : 7 nœuds, 2 branchements
conditionnels et une boucle de correction. Chaque nœud enregistre sa durée, ce qui permet de mesurer la
latence agent par agent. Toutes les dépendances (classifieur, recherche, SLM, vérificateur) sont injectées :
les tests remplacent les modèles par des doublures et tournent en quelques secondes.

## Données

- **Entraînement et test « en distribution »** : [Bitext Customer Support](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset)
  (26 872 requêtes, 27 intentions, licence CDLA-Sharing-1.0), découpé en train / validation / test de façon
  stratifiée et reproductible (graine fixe).
- **Test « hors distribution »** : `data/eval/realistic_tickets.jsonl`, 54 tickets écrits à la main (2 par
  intention), plus longs et plus naturels (contexte inutile, fautes, demandes implicites). Les phrases Bitext
  sont générées à partir de modèles et très régulières : un score parfait sur Bitext ne dit presque rien de
  la performance sur de vrais tickets.
- **Base de connaissances** : documentation d'une boutique fictive, NovaShop (`data/kb/`) : 11 fiches
  Markdown (une section par intention) et des conditions générales en PDF.
- **Tickets multimodaux d'exemple** : `data/samples/` (e-mail texte, courrier PDF, capture d'écran d'une
  erreur de paiement), générés par `scripts/make_samples.py`.

## Résultats

### Classification d'intention (27 intentions)

| Classifieur | Entraînement | Bitext test : acc. / F1 macro | Tickets réalistes : acc. / F1 macro | Latence médiane |
|---|---|---|---|---|
| tfidf_logreg | train Bitext complet | 99.7 % / 99.7 % (n=1000) | **61.1 %** / 59.2 % (n=54) | 2 ms |
| tfidf_logreg+augmentation | train Bitext complet + augmentation | 99.7 % / 99.7 % (n=1000) | **59.3 %** / 55.3 % (n=54) | 2 ms |
| slm_lora | 4000 exemples, 1 époque, cpu | 98.8 % / 98.8 % (n=1000) | **44.4 %** / 40.3 % (n=54) | 155 ms |
| slm_lora+augmentation | 4000 exemples, 1 époque, cpu | 98.2 % / 98.2 % (n=1000) | **68.5 %** / 64.1 % (n=54) | 215 ms |
| zero_shot:Qwen2.5-0.5B-Instruct | aucun (prompt) | 27.0 % / 23.2 % (n=100) | **20.4 %** / 20.5 % (n=54) | 1513 ms |
| zero_shot:Qwen2.5-1.5B-Instruct | aucun (prompt) | 59.0 % / 47.9 % (n=100) | **53.7 %** / 49.5 % (n=54) | 6602 ms |

### Recherche RAG (54 tickets réalistes, all-MiniLM-L6-v2)

| Requête | Recherche | hit@1 | hit@3 | MRR@3 | Latence médiane |
|---|---|---|---|---|---|
| texte seul | vectoriel | 66.7 % | 87.0 % | 0.756 | 12.7 ms |
| texte seul | vectoriel + reranking | 59.3 % | 88.9 % | 0.725 | 399.0 ms |
| texte + intention prédite | vectoriel | 66.7 % | 88.9 % | 0.772 | 19.3 ms |
| texte + intention prédite | vectoriel + reranking | 74.1 % | 88.9 % | 0.812 | 464.4 ms |
| texte + intention réelle (plafond) | vectoriel | 81.5 % | 100.0 % | 0.898 | 18.8 ms |
| texte + intention réelle (plafond) | vectoriel + reranking | 90.7 % | 100.0 % | 0.954 | 411.9 ms |

### Le RAG vaut-il mieux qu'une recherche par mots-clés ?

Requête : texte seul. Critère : bonne section dans les 3 premiers résultats. Intervalles à 95 %, calculés par intention.

| Recherche | Tickets réalistes (n=54) | Écart avec les mots-clés | Questions écrites par un LLM (n=108) | Écart avec les mots-clés |
|---|---|---|---|---|
| Mots-clés (BM25) | 69 % | référence | 88 % | référence |
| Vectorielle | **87 %** | **+19 points** (+6 à +31), p = 0,034 | 92 % | +4 points (-4 à +11), p = 0,47 |
| Vectorielle + reranking | 89 % | +20 points (+7 à +33), p = 0,034 | 94 % | +6 points (+1 à +13), p = 0,19 |

Les p sont corrigées pour les deux comparaisons (Holm). Détail : [`reports/FIABILITE.md`](reports/FIABILITE.md).

### Calibration des vérificateurs (38 cas : moitié fidèles, moitié aux chiffres modifiés)

| Vérificateur | Méthode | Accepte les réponses fidèles | Rejette les réponses fausses | Exactitude équilibrée |
|---|---|---|---|---|
| nli-deberta-v3-xsmall | NLI DeBERTa-v3-xsmall seul | 100.0 % | 100.0 % | **100.0 %** |
| nli-deberta-v3-xsmall | NLI + contrôle des chiffres | 100.0 % | 100.0 % | **100.0 %** |
| Qwen2.5-1.5B-Instruct | verify (SUPPORTED / NOT_SUPPORTED) | 89.5 % | 100.0 % | **94.7 %** |
| Qwen2.5-1.5B-Instruct | error? (YES / NO) | 100.0 % | 63.2 % | **81.6 %** |
| SmolLM2-360M-Instruct | verify (SUPPORTED / NOT_SUPPORTED) | 21.1 % | 89.5 % | **55.3 %** |
| Qwen2.5-0.5B-Instruct | verify (SUPPORTED / NOT_SUPPORTED) | 0.0 % | 100.0 % | **50.0 %** |
| SmolLM2-360M-Instruct | error? (YES / NO) | 63.2 % | 31.6 % | **47.4 %** |
| Qwen2.5-0.5B-Instruct | error? (YES / NO) | 0.0 % | 73.7 % | **36.8 %** |

### Vérificateur sur de vraies réponses de l'agent (15 brouillons de Qwen2.5-1.5B annotés à la main : 11 fidèles, 4 faux)

| Vérificateur | Accepte les réponses fidèles | Rejette les réponses fausses | Exactitude équilibrée |
|---|---|---|---|
| xsmall : NLI + chiffres (toutes prémisses) | 27.3 % | 100.0 % | **63.6 %** |
| xsmall : NLI + chiffres + prémisses proches | 72.7 % | 50.0 % | **61.4 %** |
| base : NLI + chiffres (toutes prémisses) | 45.5 % | 75.0 % | **60.2 %** |
| base : NLI + chiffres + prémisses proches | 81.8 % | 50.0 % | **65.9 %** |

### Agent complet : comparaison des SLM générateurs (CPU 8 cœurs, sans GPU, classifieur lora_aug, vérificateur nli)

| SLM | Paramètres | RAM | Réponses acceptées | Dont au 1er essai | Confirmées par le juge | Similarité / référence | Latence médiane (p90) | Tokens/s |
|---|---|---|---|---|---|---|---|---|
| SmolLM2-360M-Instruct | 362 M | 1406 Mo | 8.7 % | 0.0 % | 0.0 % | 0.524 | 46.4 s (62.0 s) | 7.2 |
| Qwen2.5-0.5B-Instruct | 494 M | 1935 Mo | 43.5 % | 13.0 % | 10.0 % | 0.559 | 31.2 s (52.5 s) | 3.5 |
| Qwen2.5-1.5B-Instruct | 1544 M | 4218 Mo | 26.1 % | 17.4 % | 16.7 % | 0.526 | 73.6 s (115.7 s) | 1.7 |

23 tickets sur 27 passent par le SLM, les autres sont escaladés directement (intention réservée aux humains ou confiance trop faible). Exactitude du classifieur sur ces tickets : 70.4 %. Appels à une API externe : 0.

### Moteurs d'inférence : vLLM contre Transformers (GPU T4, Qwen2.5-1.5B-Instruct en float16)

Même modèle, **mêmes 54 prompts** (tickets réalistes + contexte RAG figé dans `data/eval/bench_prompts.jsonl`),
décodage glouton, 200 tokens au plus. vLLM est interrogé par son API compatible OpenAI, en streaming, par 1 à 32
« utilisateurs » simultanés ; Transformers (le code de l'agent) traite une requête à la fois. Détail :
[`reports/INFERENCE.md`](reports/INFERENCE.md), script `scripts/bench_inference.py`, notebook `notebooks/bench_inference_colab.ipynb`.

| Moteur | Utilisateurs simultanés | Requêtes/s | Tokens/s (total) | Latence p50 (p90) | 1er token p50 | Mémoire GPU max |
|---|---|---|---|---|---|---|
| Transformers | 1 | 0,34 | 26 | 2,63 s (4,71 s) | 0,05 s | 3,3 Go |
| vLLM | 1 | 0,80 | 63 | 1,10 s (1,83 s) | 0,07 s | 12,3 Go |
| vLLM | 4 | 2,87 | 224 | 1,17 s (2,04 s) | 0,06 s | 12,3 Go |
| vLLM | 16 | 8,22 | 644 | 1,60 s (2,73 s) | 0,09 s | 12,4 Go |
| vLLM | 32 | 11,34 | 895 | 2,27 s (3,98 s) | 0,12 s | 12,4 Go |

Qualité au niveau 1 : chiffres tous présents dans la documentation pour 100 % des réponses avec les deux moteurs,
similarité avec la fiche de référence 0,608 (Transformers) et 0,605 (vLLM) ; **85 % des réponses sont identiques
au caractère près**, les autres divergent après quelques mots (noyaux de calcul float16 différents).

### Retrouver une anomalie déjà résolue (vrais tickets Jira)

À partir d'un nouveau ticket et de son log, l'outil propose les anomalies **déjà résolues** qui lui ressemblent, montre les
erreurs et méthodes communes aux deux logs, et suggère les composants à examiner.

Mesure sur 38 616 tickets « Bug » du Jira public d'Apache (HDFS, Kafka, HBase, Hadoop). Vérité terrain : 198 doublons
déclarés par les développeurs et dont l'original était déjà résolu. Chaque ticket n'est comparé qu'aux tickets résolus avant
sa création (4 076 candidats en médiane). La méthode a été réglée sur un cinquième projet, YARN, puis figée avant la mesure.

| Recherche | 1er résultat | 5 premiers | 10 premiers | Écart sur les 5 premiers |
|---|---|---|---|---|
| Mots-clés (BM25) | 39 % | 54 % | 59 % | référence |
| Sens (embeddings) | 33 % | 56 % | 64 % | +2 points (-5 à +10), p = 0,69 |
| **Fusion des deux** | 39 % | **62 %** | **73 %** | **+8 points** (+3 à +13), p = 0,009 |

Composant touché, sur 1 600 tickets récents : le bon est dans les 3 premières propositions pour **77 %** des tickets, contre
43 % en proposant toujours les composants les plus fréquents. Détail : [`reports/ANOMALIES.md`](reports/ANOMALIES.md).

## Anciens cas de réparation sur avion (`scripts/search_repairs.py`)

À partir d'un constat (« corrosion sur un longeron de plancher, cadre 25 »), l'outil propose d'anciens cas comparables, avec
la réparation faite, la position commune et un score de confiance. Données : 74 760 rapports publics de la FAA sur la
structure d'avions régionaux (ATR, CRJ, E-Jet, ERJ-145, Dash 8), de 2019 à 2026.

Mesure sur 918 constats de 2025-2026, méthode réglée sur 2023-2024 puis figée. L'outil ne voit ni la réparation, ni le même
avion, ni les rapports plus récents.

| Recherche | Un cas comparable dans les 5 premiers |
|---|---|
| Même chapitre ATA, plus récents d'abord (sans IA) | 13 % |
| Sens seul (embeddings généralistes) | 38 % |
| Mots-clés (BM25) | 46 % |
| **Mots-clés, vocabulaire d'atelier, position, un peu de sens** | **55 %**, soit +9 points (+7 à +12) |

**Sur les seuls ATR (63 constats), aucun écart n'est établi.** Détail et limites : [`reports/REPARATIONS.md`](reports/REPARATIONS.md).

## Ce que montrent les mesures

- **Sur des tickets techniques, le sens seul ne bat pas les mots-clés.** Les noms de classes et d'erreurs sont déjà de très
  bons mots-clés. Les deux recherches trouvent des tickets différents : c'est leur fusion qui apporte un gain.

- **Hors distribution, tout s'effondre.** Tous les classifieurs dépassent 98 % sur le test Bitext, mais
  tombent entre 44 % et 69 % sur les tickets écrits à la main. Le LoRA entraîné sur Bitext brut fait même
  moins bien que TF-IDF (44 % contre 61 %) : il a appris le style très régulier de Bitext.
- **L'augmentation de données change le classement.** Entraîné sur des phrases Bitext insérées dans des
  e-mails réalistes (formule d'appel, contexte, numéro de commande, signature), le même LoRA passe de 44 % à
  **68,5 %** et devient le meilleur classifieur ; TF-IDF, lui, n'en profite pas. C'est ce classifieur que
  l'agent utilise (choix automatique sur le jeu réaliste, ce qui rend son score légèrement optimiste).
- **Le reranking n'a pas été retenu.** Le cross-encoder améliore le premier résultat quand l'intention est
  ajoutée à la requête, mais pas le hit@3 (les 3 passages donnés au SLM) et il multiplie la latence de la
  recherche par 20 à 30. Il reste disponible (`kb.rerank: true`).
- **Le RAG bat les mots-clés sur les tickets réalistes, mais des questions générées l'auraient peut-être caché.**
  Sur 108 questions écrites par Qwen3-4B à partir de la documentation, l'écart tombe de 19 à 4 points. Ces questions
  reprennent davantage les mots de la documentation (40 % contre 27 %), ce qui peut aider la recherche par mots-clés.
  **C'est un indice, pas une preuve** : la différence entre les deux jeux donne p = 0,06, et p = 0,19 sans les
  8 questions mal formées.
- **54 tickets ne suffisent pas pour départager deux bons systèmes.** Il faudrait environ 245 questions indépendantes
  pour détecter un écart de 10 points, et près de 1 000 pour 5 points.
- **Un juge SLM n'est fiable qu'à partir de 1,5 B paramètres.** SmolLM2-360M et Qwen2.5-0.5B répondent
  presque toujours la même chose (exactitude équilibrée ≈ 50 %). La formulation du prompt compte aussi
  (94,7 % contre 81,6 % pour le même modèle).
- **Le vérificateur est le goulot d'étranglement.** Sur le jeu de calibration (sections recopiées contre
  chiffres modifiés), le vérificateur NLI est parfait ; sur de vraies réponses, il rejette encore 8 réponses
  fidèles sur 11, car un petit modèle NLI juge « contredites » des paraphrases ou des formules de politesse.
  Les variantes testées (prémisses filtrées par similarité, modèle NLI 8 fois plus gros) échangent des
  faux rejets contre des réponses fausses acceptées, sans gain net sur 15 cas. J'ai gardé la version
  stricte : en support client, une escalade vers un humain coûte moins cher qu'une réponse fausse. Le
  tableau de l'agent a été mesuré avant la correction des numéros de liste (« 1. 2. 3. » comptés comme
  chiffres inventés), qui concernait 3 des 23 tickets avec Qwen2.5-1.5B.
- **Le modèle le plus gros n'est pas celui qui répond le plus.** Qwen2.5-0.5B voit plus de réponses
  acceptées que Qwen2.5-1.5B, mais le juge (Qwen2.5-1.5B) en confirme une plus faible part. Sur CPU, le
  1,5 B produit 1,7 token/s, soit 74 s par ticket : il faudrait un GPU ou un modèle quantifié pour un usage
  réel.
- **vLLM sert 34 fois plus de requêtes sur le même GPU, à qualité équivalente.** Seul, il répond 2,4 fois
  plus vite que Transformers (1,1 s contre 2,6 s) ; à 32 utilisateurs simultanés, il traite 11,3 requêtes/s avec
  une latence médiane de 2,3 s, quand Transformers, qui ne traite qu'une requête à la fois, plafonne à 0,34 requête/s. Le
  gain vient du regroupement continu des requêtes (*continuous batching*) et du cache des préfixes : le prompt
  système, commun à toutes les requêtes, est réutilisé (environ 80 % de préfixe trouvé en cache dans le journal).
- **La mémoire affichée n'est pas la mémoire utile.** vLLM réserve d'emblée 85 % du GPU (12,3 Go, réglable par
  `--gpu-memory-utilization`) pour son cache KV : 311 000 tokens, soit jusqu'à 76 requêtes de 4 096 tokens en
  parallèle ; Transformers n'utilise que 3,3 Go mais ne sert qu'un utilisateur à la fois. Pour dimensionner un
  serveur, il faut raisonner en utilisateurs simultanés et en latence acceptable, pas en mémoire occupée.
- **Le matériel compte.** Le T4 (2018, architecture Turing) n'a ni bfloat16 ni FlashAttention 2 : vLLM se
  rabat sur des noyaux Triton. Un GPU plus récent (L4, A10, capacité de calcul ≥ 8) devrait faire mieux ;
  non mesuré ici. Le démarrage de vLLM (compilation, graphes CUDA) prend 2 min 43 s.

## Limites et suites

- Anomalies similaires : 38 % des originaux ne sont pas dans les 5 premiers. Seuls les doublons reliés dans Jira comptent ;
  une proposition utile mais non déclarée est comptée fausse. Les textes et composants sont ceux d'aujourd'hui, parfois
  modifiés après l'ouverture du ticket. L'outil propose des pistes, il ne diagnostique pas ; il n'est pas relié à l'agent.

- Jeux d'évaluation petits (54 tickets, 15 réponses annotées) : les écarts de quelques points ne sont pas
  significatifs.
- Banc d'inférence : un seul GPU (T4) et un seul modèle ; Ollama (modèles quantifiés GGUF, sur CPU) se mesure
  avec le même client (`--engine openai --server ollama`), pas encore fait.
- Évaluation avec des utilisateurs : le protocole, la page et l'analyse sont prêts ([`study/`](study/README.md)), mais
  **l'étude n'a pas encore été menée**. Elle mesurera le temps, les réponses justes et les erreurs de l'assistant que
  personne ne remarque.
- Pistes : vérificateur NLI fine-tuné sur des paires réponse / documentation du domaine, quantification
  (GGUF, int8) pour la latence, fine-tuning du générateur sur des réponses de référence.


## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install -e ".[dev]"
```

## Utilisation

```bash
# Traiter un ticket (texte, PDF ou image)
python scripts/run_ticket.py data/samples/ticket_screenshot.png
python scripts/run_ticket.py --text "Where is my order NS-128840? It was supposed to arrive yesterday."

# API
uvicorn support_agent.api:app --port 8000
curl -F "file=@data/samples/ticket_letter.pdf" http://localhost:8000/tickets
curl -F "text=Do you deliver to pickup points?" http://localhost:8000/tickets

# Docker
docker build -t support-agent . && docker run -p 8000:8000 -v hf-cache:/models-cache support-agent
```

```bash
# Anciens cas de réparation : télécharger les rapports de la FAA, calculer les vecteurs, chercher
python scripts/fetch_sdr.py && python scripts/embed_sdr.py
python scripts/search_repairs.py ATR "CORROSION ON FLOOR BEAM AT FRAME 25, LEFT SIDE"

# Anomalies déjà résolues : télécharger les tickets, calculer les vecteurs, chercher
python scripts/fetch_jira.py HDFS && python scripts/embed_jira.py HDFS
python scripts/search_incidents.py HDFS --title "DataNode fails to start" --log erreur.log
```

## Reproduire les résultats

```bash
python scripts/make_samples.py                     # PDF de la base + tickets d'exemple
python scripts/train_baseline.py                   # TF-IDF (20 s)
python scripts/train_lora.py --max-train 4000      # LoRA sur CPU (~15 min), ou notebooks/finetune_lora_colab.ipynb sur GPU
python scripts/evaluate_classifiers.py             # reports/classification.json
python scripts/evaluate_retrieval.py               # reports/retrieval.json
python scripts/generate_questions.py               # questions écrites par un LLM (serveur llama.cpp sur le port 8091)
python scripts/evaluate_reliability.py             # reports/FIABILITE.md : RAG contre mots-clés, incertitude
python scripts/fetch_jira.py                       # tickets publics d'Apache (quelques minutes)
python scripts/embed_jira.py                       # vecteurs sur CPU (≈ 35 min)
python scripts/evaluate_incidents.py               # reports/ANOMALIES.md : anomalies déjà résolues
python scripts/evaluate_judge.py                   # reports/judge_calibration.json
python scripts/evaluate_verifier_real.py           # reports/verifier_real.json
python scripts/evaluate_agent.py --all             # reports/agent_*.json (≈ 1 h sur CPU)
python scripts/make_report.py                      # reports/RESULTS.md
python scripts/bench_inference.py prepare          # prompts figés du banc d'inférence ; puis notebooks/bench_inference_colab.ipynb (GPU)
pytest -q && ruff check .
```

## Structure

```
src/support_agent/
  ingestion.py    texte, PDF (pypdf), image (OCR RapidOCR)
  classifier.py   TF-IDF, SLM zero-shot, SLM + LoRA (interface commune)
  kb.py           base de connaissances, découpage, embeddings, recherche (LangChain)
  llm.py          SLM local (Transformers) exposé comme modèle de chat LangChain
  grounding.py    vérificateurs : NLI + contrôle des chiffres, ou juge SLM
  stats.py        intervalles, comparaisons appariées, taille d'échantillon
  incidents.py    recherche d'anomalies déjà résolues (tickets Jira et logs)
  study.py        analyse de l'étude utilisateur
  graph.py        orchestration multi-agents (LangGraph)
  api.py          API FastAPI
scripts/          entraînement, évaluations, rapport
notebooks/        fine-tuning LoRA sur GPU (Colab)
study/            étude utilisateur : protocole, tâches, page hors ligne
tests/            pytest (doublures de modèles, pas de téléchargement de SLM sauf le test NLI marqué « slow »)
```
