<div align="center">

# 🌍 African Health QA

**Assistant de questions-réponses médicales multilingue pour 8 langues africaines**

<img src="docs/zindi_challenge_card.png" alt="Challenge Zindi — Multilingual Health Question Answering in Low-Resource African Languages by ITU, doté de 5000 USD" width="700">

</div>

---

## Le projet

Une question de santé maternelle, sexuelle ou reproductive, posée dans une
langue africaine peu dotée en ressources numériques (akan, amharique,
luganda, swahili...), obtient une réponse fiable, dans la même langue,
générée par un modèle de langage spécialisé.

Ce projet a été développé dans le cadre du **challenge Zindi/ITU
"Multilingual Health Question Answering in Low-Resource African
Languages"** (doté de 5 000 $), où l'objectif était de répondre
automatiquement à des questions de santé dans 8 combinaisons
langue × pays, en s'appuyant sur un corpus d'entraînement de ~36 500
paires question-réponse.

**Score final sur le leaderboard public : 0.620** — soumission actuellement
en cours de revue de code par les organisateurs.

```
Score = 0.37 × ROUGE-1 F1  +  0.37 × ROUGE-L F1  +  0.26 × Jugement LLM
```

## Architecture

Pour chaque question, le [module RAG](scripts/rag.py) interroge l’index
FAISS du couple langue-pays, puis un CrossEncoder reclasse les questions
similaires. Le module intègre jusqu’à trois extraits de réponses dans le
prompt de Llama 3.1 8B, adapté avec LoRA. Le décodage varie selon la langue.

```
Question
   │
   ▼
Embedding BGE-M3 (multilingue, 1024 dim)
   │
   ▼
Recherche FAISS (index par couple langue-pays)
   │
   ▼
Reclassement par CrossEncoder → jusqu’à 3 contextes
   │
   ▼
Construction du prompt (langue, contextes et question)
   │
   ▼
Llama-3.1-8B-Instruct + LoRA (fine-tuné sur Train+Val)
   │
   ▼
Réponse dans la langue de la question
```

| Composant | Choix technique |
|---|---|
| Modèle de base | `meta-llama/Llama-3.1-8B-Instruct` |
| Fine-tuning | LoRA (r=16, α=32), SFT complet via TRL |
| Retriever | `BAAI/bge-m3` (embeddings denses multilingues) |
| Reranker | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` |
| Décodage | Greedy déterministe pour l'amharique ; échantillonnage (n=3) + sélection CrossEncoder pour les autres langues |

## Résultats

| Étape | Score LB |
|---|---|
| Premier modèle (mT0-XXL + reranking TF-IDF) | 0.497 |
| Llama-3.1-8B + LoRA + reranking FAISS | 0.606 |
| + retriever BGE-M3, contextes enrichis | 0.613 |
| + décodage adaptatif par langue (version finale) | **0.620** |

## Structure du dépôt

| Fichier | Contenu |
|---|---|
| [`scripts/rag.py`](scripts/rag.py) | Recherche des questions similaires, reclassement et construction du prompt |
| [`docs/RAPPORT_TECHNIQUE.md`](docs/RAPPORT_TECHNIQUE.md) | Architecture, choix techniques et pistes d’amélioration |
| [`results/journal_soumissions.md`](results/journal_soumissions.md) | Méthodes et scores des 18 soumissions |
| [`requirements.txt`](requirements.txt) | Dépendances Python |

## Compétition

[Multilingual Health Question Answering in Low-Resource African Languages](https://zindi.africa/) — challenge organisé par l'**ITU** (International Telecommunication Union) sur la plateforme Zindi, doté de 5 000 $.
Langues couvertes : akan (Ghana), amharique (Éthiopie), anglais (Éthiopie, Ghana, Kenya, Ouganda), luganda (Ouganda), swahili (Kenya).
