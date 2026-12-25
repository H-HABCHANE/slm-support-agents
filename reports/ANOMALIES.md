# Retrouver une anomalie déjà résolue

Fichier produit par `scripts/evaluate_incidents.py`. Tickets « Bug » du Jira public d'Apache : HDFS (7299), KAFKA (9359), HBASE (13536), HADOOP (8422).

## Recherche parmi les tickets déjà résolus (critère principal)

198 doublons réels, 185 groupes indépendants ; en médiane 4076 tickets candidats.

| Recherche | 1er résultat | 5 premiers | 10 premiers | Écart sur les 5 premiers | p (Holm) |
|---|---|---|---|---|---|
| mots-clés (BM25) | 39 % | 54 % [47 ; 61] | 59 % | référence |  |
| sens (embeddings) | 33 % | 56 % [49 ; 63] | 64 % | +2 pts [-5 ; +10] | 0.691 |
| fusion des deux | 39 % | 62 % [55 ; 69] | 73 % | +8 pts [+3 ; +13] | 0.009 |

Dans les 5 premiers, selon le contenu et le projet :

| Tickets | n | mots-clés (BM25) | sens (embeddings) | fusion des deux |
|---|---|---|---|---|
| avec un log d'erreur | 89 | 56 % | 51 % | 62 % |
| sans log | 109 | 52 % | 61 % | 62 % |
| HDFS | 69 | 46 % | 57 % | 59 % |
| KAFKA | 56 | 55 % | 46 % | 59 % |
| HBASE | 36 | 61 % | 69 % | 69 % |
| HADOOP | 37 | 59 % | 57 % | 65 % |

## Recherche parmi tous les tickets déjà ouverts, résolus ou non

625 doublons réels, 555 groupes indépendants ; en médiane 4356 tickets candidats.

| Recherche | 1er résultat | 5 premiers | 10 premiers | Écart sur les 5 premiers | p (Holm) |
|---|---|---|---|---|---|
| mots-clés (BM25) | 42 % | 58 % [54 ; 62] | 64 % | référence |  |
| sens (embeddings) | 37 % | 59 % [55 ; 63] | 67 % | +1 pts [-3 ; +5] | 0.640 |
| fusion des deux | 42 % | 65 % [61 ; 69] | 73 % | +7 pts [+4 ; +10] | 0.000 |

Dans les 5 premiers, selon le contenu et le projet :

| Tickets | n | mots-clés (BM25) | sens (embeddings) | fusion des deux |
|---|---|---|---|---|
| avec un log d'erreur | 245 | 56 % | 53 % | 60 % |
| sans log | 380 | 60 % | 63 % | 68 % |
| HDFS | 201 | 58 % | 62 % | 65 % |
| KAFKA | 177 | 54 % | 53 % | 59 % |
| HBASE | 106 | 58 % | 57 % | 65 % |
| HADOOP | 141 | 63 % | 65 % | 72 % |

## Composant touché (1600 tickets récents)

| Méthode | 1re proposition | 3 premières |
|---|---|---|
| composants les plus fréquents (référence) | 22 % | 43 % |
| mots-clés (BM25) | 52 % | 74 % |
| sens (embeddings) | 55 % | 75 % |
| fusion des deux | 57 % | 77 % |
