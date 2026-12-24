# Fiabilité de l'évaluation de la recherche

Fichier produit par `scripts/evaluate_reliability.py`. Critère : la bonne section est dans les 3 premiers résultats (hit@3). Requête : texte seul.

## Tickets réalistes (54 questions, 27 intentions)

| Recherche | hit@3 | Intervalle à 95 % | Écart avec les mots-clés | p corrigée (Holm) |
|---|---|---|---|---|
| mots-clés (BM25) | 37/54 (69 %) | 54 % à 81 % | référence |  |
| vectorielle | 47/54 (87 %) | 78 % à 94 % | +19 pts [+6 ; +31] | 0.034 |
| vectorielle + reranking | 48/54 (89 %) | 80 % à 96 % | +20 pts [+7 ; +33] | 0.034 |

Mots de la question déjà présents dans la bonne section : 27 %.

## Questions écrites par un LLM (108 questions, 27 intentions)

| Recherche | hit@3 | Intervalle à 95 % | Écart avec les mots-clés | p corrigée (Holm) |
|---|---|---|---|---|
| mots-clés (BM25) | 95/108 (88 %) | 80 % à 94 % | référence |  |
| vectorielle | 99/108 (92 %) | 85 % à 97 % | +4 pts [-4 ; +11] | 0.465 |
| vectorielle + reranking | 102/108 (94 %) | 90 % à 98 % | +6 pts [+1 ; +13] | 0.188 |

Mots de la question déjà présents dans la bonne section : 40 %.

## Les questions générées donnent-elles la même conclusion ?

Le gain de la recherche vectorielle est plus grand de 15 points sur les tickets réalistes (intervalle à 95 % : +2 à +29 ; p = 0.062, comparaison par intention). Sans les 8 questions mal formées : 12 points, p = 0.185.

## Nombre de questions nécessaires

Pour détecter un écart entre deux systèmes testés sur les mêmes questions (80 % de puissance, seuil 5 %), avec 31 % de questions où un seul des deux réussit (valeur observée, la plus élevée) :

| Écart à détecter | Questions indépendantes |
|---|---|
| 5 points | 987 |
| 10 points | 245 |
| 20 points | 60 |

Les intervalles et les tests regroupent les questions d'une même intention, qui ne sont pas indépendantes.
