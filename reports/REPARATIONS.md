# Une IA retrouve-t-elle d'anciens cas de réparation comparables ?

Quand un défaut de structure est trouvé, savoir comment un cas proche a été traité fait gagner du temps. Cette étude mesure
ce qu'une recherche automatique apporte, et ce qu'elle rate, sur de vrais rapports.

**Ce que ce n'est pas :** une aide à la décision de réparation. Un résultat est une piste à vérifier par un ingénieur ; il ne
remplace ni le manuel de réparation (SRM), ni l'accord du constructeur. Aucun lien avec ATR ni avec la FAA.

## Données et règles

- [Service Difficulty Reports](https://www.faa.gov/av-info/download_SDR) de la FAA, 2019 à 2026 : 74 760 rapports sur la
  structure (ATA 51 à 57) d'avions régionaux, dont 742 sur ATR 42 et 72. Les textes ne sont pas republiés ici.
- **Requête :** le constat seul, coupé avant la réparation.
- **Candidats :** rapports plus anciens, même famille d'avions, **autre avion** (14 495 en médiane).
- **Cas comparable :** même chapitre ATA, même pièce, même dommage, et même endroit (à 20 pouces ou un cadre près). Ces
  informations viennent de champs séparés, que la recherche n'utilise pas.
- **Réglage** sur 2023-2024, choix enregistrés dans Git, puis **mesure** sur 2025-2026. Au plus 5 constats par avion. Les
  intervalles tirent des avions entiers.

## Résultats : 918 constats, 371 avions

| Recherche | 1er résultat | 5 premiers | 10 premiers | Écart sur les 5 premiers | p (Holm) | Avec fautes de frappe |
|---|---|---|---|---|---|---|
| Même chapitre ATA, plus récents d'abord (sans IA) | 3 % | 13 % [11 ; 15] | 24 % | -33 pts [-37 ; -29] | < 0,001 | |
| Mots-clés (BM25) | 21 % | 46 % [42 ; 50] | 58 % | référence | | 47 % |
| Sens seul (all-MiniLM-L6-v2) | 15 % | 38 % [35 ; 42] | 49 % | -8 pts [-11 ; -4] | < 0,001 | 35 % |
| Fusion des deux | 21 % | 46 % [42 ; 50] | 59 % | 0 pt [-3 ; +3] | 1,0 | 46 % |
| Mots-clés, vocabulaire d'atelier et position | 25 % | 53 % [50 ; 57] | 66 % | +8 pts [+5 ; +10] | < 0,001 | 53 % |
| **La même, avec un peu de sens** | **26 %** | **55 %** [52 ; 59] | **66 %** | **+9 pts [+7 ; +12]** | < 0,001 | 55 % |

- **L'IA générique seule est moins bonne que les mots-clés.** Elle comprend mal les abréviations et les positions.
- **Le gain vient surtout du métier :** « LH », « STGR », « FR 25 » et deux stations proches doivent être reconnus.
- **Le vocabulaire de l'exploitant aide.** Pour retrouver un cas d'un **autre** exploitant, on tombe à 32 % (contre 25 %
  par mots-clés).
- Selon l'avion : 66 % sur ERJ-145, 58 % sur CRJ, 41 % sur E-Jet.

### Temps gagné

Nombre médian de rapports à lire avant le premier cas comparable : **37** en triant par chapitre et date, 7 par mots-clés,
**4** avec l'outil. Une recherche prend moins de 0,05 s. C'est un indicateur : **aucun ingénieur n'a été chronométré.**

### Peut-on se fier au score de confiance ?

En partie seulement. Sur 1 175 constats, dont 257 sans aucun cas comparable :

- score d'au moins 0,8 (54 % des constats) : un bon cas dans les 5 premiers pour 58 % ;
- score plus faible : 26 %, l'outil affiche alors « confiance faible » ;
- **mais 27 % des constats sans cas comparable reçoivent quand même un score élevé.** Ce score trie, il ne garantit rien.

### Sur les ATR

Le critère est plus large (sans la position, saisie dans 26 rapports seulement) et porte sur 63 constats depuis 2020.
**Aucun écart n'est établi** : 68 % [54 ; 81] pour l'outil, 63 % par mots-clés, 75 % en triant simplement par chapitre. Avec
seulement 742 rapports, venant surtout d'un même exploitant, parcourir le chapitre suffit souvent.

## Limites

- « Comparable » est déduit de champs saisis à la main. Un cas utile mais codé autrement est compté faux, et l'inverse aussi.
  Aucun spécialiste des structures n'a jugé les résultats.
- Le constat est séparé de la réparation par des mots repères ; la coupure est parfois trop courte ou trop longue.
- 45 % des recherches n'ont pas de cas comparable dans les 5 premiers.
- Pas de plans, de photos ni de dimensions du dommage, pourtant essentiels pour choisir une réparation.

**Pistes :** faire juger les résultats par des ingénieurs, chronométrer une vraie recherche, adapter le modèle de sens au
vocabulaire des structures, ajouter les dimensions du dommage.

## Reproduire

```bash
python scripts/fetch_sdr.py            # environ 250 Mo à télécharger
python scripts/embed_sdr.py            # environ 25 min sur CPU
python scripts/evaluate_repairs.py     # -> reports/repairs.json
```

15 erreurs introduites volontairement dans le code : 14 ont été détectées par les tests, et un test a été renforcé pour la dernière.
