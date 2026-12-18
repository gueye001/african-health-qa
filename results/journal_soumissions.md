# Journal des soumissions

[Architecture](../README.md#architecture) · [Interprétation du score](../README.md#évaluation)

Les scores publics sont arrondis à trois décimales. Les noms **Llama** et **Qwen** désignent
respectivement Llama 3.1 8B Instruct et Qwen2.5 7B Instruct, adaptés avec LoRA.
La colonne « Époque » indique le nombre de passages sur le corpus lorsqu’il est connu.

| N° | Modèle ou méthode | Époque | Recherche | Décodage ou sélection | Score public |
|---:|---|---:|---|---|---:|
| 1 | mT0-XXL | — | TF-IDF sur les n-grammes de caractères | Recherche en faisceau | 0,497 |
| 2 | Qwen | — | MiniLM, FAISS et CrossEncoder | Déterministe | 0,559 |
| 3 | Qwen | 10 | MiniLM, FAISS et CrossEncoder | Déterministe | 0,560 |
| 4 | Qwen et Llama | — | MiniLM, FAISS et CrossEncoder | Déterministe, choix par longueur | 0,580 |
| 5 | Llama | 5 | MiniLM, FAISS et CrossEncoder | Déterministe | 0,596 |
| 6 | Qwen et Llama | — | MiniLM, FAISS et CrossEncoder | Déterministe, choix par langue | 0,570 |
| 7 | Recherche directe | — | MiniLM et FAISS | Réponse existante si similarité ≥ 0,90 | 0,513 |
| 8 | Llama | 8 | MiniLM, FAISS et CrossEncoder | Déterministe | 0,606 |
| 9 | Llama | 10 | MiniLM, FAISS et CrossEncoder | Déterministe | 0,591 |
| 10 | Llama | — | BGE-M3 v1, 3 exemples | Déterministe, écart de consigne | 0,408 |
| 11 | Llama | 6 | BGE-M3 v2, 3 exemples | Déterministe | 0,608 |
| 12 | Llama | 7 | BGE-M3 v2, 3 exemples | Déterministe | 0,612 |
| 13 | Llama | 8 | BGE-M3 v2, 3 exemples | Déterministe | 0,608 |
| 14 | Llama | 10 | BGE-M3 v2, 3 exemples | Déterministe | 0,605 |
| 15 | Llama | 7 | BGE-M3 v2, 5 exemples | Déterministe | 0,613 |
| 16 | Llama | — | BGE-M3, 5 exemples | 3 réponses, sélection par CrossEncoder | 0,614 |
| 17 | Llama | — | BGE-M3, 5 exemples | 3 réponses, sélection par CrossEncoder et correctif amharique | 0,616 |
| 18 | Llama | — | BGE-M3, 5 exemples | Déterministe en amharique, échantillonnage pour les autres langues | **0,620** |

## Suivi de la validation

La série BGE-M3 v2 à trois exemples a été suivie sur un échantillon de 320 paires.

| Époque | Perte de validation | Soumission |
|---:|---:|---:|
| 6 | 0,0748 | 11 |
| 7 | 0,0587 | 12 |
| 8 | 0,0491 | 13 |
| 9 | 0,0459 | Non soumise |
| 10 | 0,0415 | 14 |
