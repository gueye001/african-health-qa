# African Health QA

**Répondre aux questions de santé maternelle, sexuelle et reproductive dans la langue de la personne qui les pose.**

Le projet combine le **fine-tuning supervisé de Llama 3.1 8B avec LoRA** et la **génération augmentée par la recherche (RAG)**.

[Compétition Zindi](https://zindi.world/competitions/multilingual-health-question-answering-in-low-resource-african-languages-challenge) · [Architecture](#architecture) · [Résultats](#résultats) · [Rapport technique](docs/RAPPORT_TECHNIQUE.md)

## Contexte

Comment obtenir en luganda une réponse à une question sur le suivi de grossesse quand
les ressources disponibles sont en anglais ? Demander à un proche de traduire l’échange,
c’est parfois devoir lui confier des informations intimes.

En Afrique subsaharienne, cette barrière linguistique complique l’accès à l’information
sur la santé. Les modèles de langue entraînés surtout sur des textes en anglais peinent
à comprendre les nuances d’une question et à y répondre avec précision dans les langues
peu représentées dans leurs données d’entraînement.

Du 30 avril au 21 juin 2026, l’Union internationale des télécommunications (UIT) a proposé
sur Zindi le [Multilingual Health Question Answering in Low-Resource African Languages Challenge](https://zindi.world/competitions/multilingual-health-question-answering-in-low-resource-african-languages-challenge).

## Objectif du défi

Le défi consistait à entraîner un modèle multilingue capable de répondre à **2 618 questions**
en **akan, amharique, anglais, luganda ou swahili**. Pour chaque question, le modèle devait
rédiger une réponse exacte, complète et adaptée au contexte local, dans la langue d’origine.
À terme, un tel système pourrait aider les agents de santé à préparer des explications
destinées aux patients dans leur propre langue.

### Données du défi

Zindi a fourni **36 501 paires question-réponse** pour l’entraînement et la validation.
Pour le test, les réponses de référence sont restées masquées.

| Ensemble | Volume | Contenu |
|---|---:|---|
| Entraînement | 29 815 | Questions et réponses de référence |
| Validation | 6 686 | Questions et réponses de référence |
| Test | 2 618 | Questions, langue et pays, sans les réponses |

La [fiche des données de Zindi](https://zindi.world/competitions/multilingual-health-question-answering-in-low-resource-african-languages-challenge/data) annonce neuf combinaisons langue-pays.
Le [rapport du projet](docs/RAPPORT_TECHNIQUE.md) en détaille huit. L’anglais, par exemple,
y figure pour l’Éthiopie, le Ghana, le Kenya et l’Ouganda.

## Architecture

### 1. Fine-tuning supervisé de Llama avec LoRA

Nous avons d’abord adapté **Llama 3.1 8B Instruct** aux questions de santé dans les cinq langues.
Pour cet entraînement supervisé (*supervised fine-tuning*, SFT), nous avons utilisé les paires
question-réponse issues de `Train.csv` et `Val.csv`. Chaque réponse de référence servait de cible
pour apprendre au modèle à répondre dans la langue de la question.

Avec **LoRA**, les poids du modèle de base restent fixes. L’entraînement ajuste les paramètres
d’un adaptateur de rang 16 (α = 32) à l’aide de la bibliothèque TRL.

```mermaid
flowchart LR
    L["Llama 3.1 8B Instruct"] --> T["Fine-tuning supervisé<br/>LoRA et TRL"]
    D["Paires question-réponse<br/>Train + Val"] --> T
    T --> M["Llama 3.1 8B<br/>+ adaptateur LoRA entraîné"]
```

### 2. Génération augmentée par la recherche (RAG)

Pour chaque nouvelle question, le système recherche des exemples pertinents dans le corpus.
Il les ajoute à la consigne transmise au **modèle déjà adapté par LoRA**. Le contexte change
ainsi d’une question à l’autre, sans nouvel entraînement.

BGE-M3 convertit la question en vecteur. FAISS recherche les questions les plus proches
dans l’index correspondant à la langue et au pays indiqués. Pour une question en anglais
associée au Kenya, la recherche se limite donc aux exemples kényans en anglais.
Le CrossEncoder reclasse ces exemples. Dans la meilleure soumission, les cinq questions
les mieux classées et leurs réponses de référence servent de contexte à Llama.

```mermaid
flowchart TD
    Q["Question, langue et pays"] --> R["Recherche de questions similaires<br/>BGE-M3 et FAISS"]
    I["Corpus indexé par langue et par pays"] --> R
    R --> C["Reclassement par le CrossEncoder"]
    C --> P["Question et cinq exemples retenus"]
    P --> G["Génération avec Llama 3.1 8B<br/>+ adaptateur LoRA entraîné"]
    G -->|Amharique| A["Décodage déterministe"]
    G -->|Quatre autres langues| B["Trois réponses candidates<br/>Sélection par le CrossEncoder"]
    A --> F["Réponse dans la langue de la question"]
    B --> F
```

#### Pourquoi un traitement particulier pour l’amharique ?

Dans les essais en amharique, les réponses générées par échantillonnage contenaient souvent
des caractères illisibles ou des fragments de la consigne. Pour cette langue, le modèle
choisit donc à chaque étape le token le plus probable. Pour les quatre autres langues,
il génère trois réponses candidates et le CrossEncoder en sélectionne une.

<details>
<summary>Paramètres techniques</summary>

| Composant | Configuration |
|---|---|
| Modèle | `meta-llama/Llama-3.1-8B-Instruct` |
| Adaptation supervisée | LoRA de rang 16, α = 32, avec TRL |
| Représentation des questions | `BAAI/bge-m3`, vecteurs de 1 024 dimensions |
| Reclassement | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` |
| Échantillonnage hors amharique | Trois réponses par question, température de 0,4 |

</details>

## Résultats

Le meilleur score public consigné dans le [journal des soumissions](results/journal_soumissions.md)
est de **0,620**. Pour chaque question, la soumission n° 18 utilisait les cinq exemples les mieux
classés et adaptait le décodage à la langue.

| Soumission | Configuration | Score public |
|---:|---|---:|
| 1 | mT0-XXL et recherche TF-IDF | 0,497 |
| 8 | Llama 3.1 8B avec LoRA, MiniLM, FAISS et CrossEncoder | 0,606 |
| 12 | BGE-M3 avec trois exemples de contexte | 0,612 |
| 15 | BGE-M3 avec cinq exemples de contexte | 0,613 |
| 18 | Cinq exemples et décodage adapté à la langue | **0,620** |

Entre les soumissions 12 et 15, le passage de trois à cinq exemples a fait progresser le score
de **0,001 point**. Les changements apportés ensuite à la génération et à la sélection des
réponses ont porté le score de **0,613 à 0,620**.

## Comment lire le score ?

Selon le [barème de Zindi](https://zindi.world/competitions/multilingual-health-question-answering-in-low-resource-african-languages-challenge), le score public combine trois mesures.

| Mesure | Poids | Ce que la mesure évalue |
|---|---:|---|
| ROUGE-1 F1 | 37 % | Les mots communs à la réponse générée et à la référence |
| ROUGE-L F1 | 37 % | La plus longue suite de mots commune aux deux réponses, dans le même ordre |
| LLM-as-a-Judge | 26 % | L’exactitude des faits, la couverture des informations attendues et la qualité de la langue |

Zindi a calculé le score public sur environ 30 % du jeu de test. Le
[classement final](https://zindi.world/competitions/multilingual-health-question-answering-in-low-resource-african-languages-challenge/leaderboard) repose sur les 70 % restants.
Le score de compétition ne suffit pas à établir la fiabilité clinique du modèle.

## Structure du dépôt

| Ressource | Contenu |
|---|---|
| [Rapport technique](docs/RAPPORT_TECHNIQUE.md) | Architecture, entraînement et analyse des erreurs |
| [Journal des soumissions](results/journal_soumissions.md) | Configurations et scores des 18 essais |
| [Dépendances](requirements.txt) | Bibliothèques Python utilisées pour les expériences |
| [Capture de la page Zindi](docs/zindi_challenge_card.png) | Archive de la compétition pendant la revue des soumissions |
