# Étude utilisateur : l'assistant aide-t-il vraiment ?

**État : protocole et outils prêts, étude pas encore menée. Aucun résultat humain n'est présenté dans ce dépôt.**

## Question

Une personne répond-elle plus juste et plus vite avec l'assistant RAG qu'avec une recherche par mots-clés ?
Et remarque-t-elle les erreurs de l'assistant ?

## Protocole

- 12 demandes de clients, réparties en deux séries de 6. Chaque participant traite une série avec l'assistant et
  l'autre avec la recherche. Quatre groupes équilibrent l'ordre des outils et celui des séries.
- Les réponses de l'assistant sont de vraies réponses de Qwen2.5-1.5B, avant vérification. Dans chaque série,
  **2 sur 6 sont fausses**. C'est plus défavorable que l'agent complet, qui bloque une partie des erreurs.
- Mesures fixées avant l'étude : réponses justes, temps, **erreurs de l'assistant non remarquées**, sources ouvertes.
- L'unité d'analyse est le participant. Viser un multiple de 4 participants. Avec moins de 8, l'étude ne sert qu'à
  tester le protocole.

## Lancer

```bash
python scripts/user_study.py build                 # crée study/etude.html, utilisable hors ligne
python scripts/user_study.py analyse study/reponses/
```

Donner les codes P01, P02, P03… dans l'ordre. La page n'envoie rien : chaque participant télécharge son fichier et le
remet. Les réponses ne sont pas publiées (`.gitignore`).

## Limites

- Boutique fictive, demandes en anglais : le résultat ne se transpose pas à un métier technique.
- Les questions à choix sont plus faciles que la rédaction d'une réponse.
- Les participants savent que l'assistant peut se tromper, ce qui peut les rendre plus prudents.
- La recherche de la page est une version simplifiée (mots pondérés par leur rareté), pas exactement BM25.
