# African Health QA

**Répondre aux questions de santé maternelle, sexuelle et reproductive dans la langue de la personne qui les pose.**

Nous avons d’abord adapté **Llama 3.1 8B Instruct** par fine-tuning supervisé avec **LoRA**.
Pour chaque nouvelle question, la génération augmentée par la recherche (**RAG**) fournit
ensuite au modèle des exemples pertinents dans la langue de la question.

[Contexte](#contexte) · [Architecture](#architecture) · [Résultats](#résultats) · [Journal des 18 soumissions](results/journal_soumissions.md)

## Contexte

Comment obtenir en luganda une réponse à une question sur le suivi de grossesse quand
les ressources disponibles sont en anglais ? Demander à un proche de traduire l’échange,
c’est parfois devoir lui confier des informations intimes.

En Afrique subsaharienne, cette barrière linguistique complique l’accès à l’information
sur la santé. Les modèles entraînés surtout sur des textes en anglais peinent à saisir
les nuances d’une question dans les langues peu représentées dans leurs données.

Du 30 avril au 21 juin 2026, l’Union internationale des télécommunications (UIT) a proposé
sur Zindi le [Multilingual Health Question Answering in Low-Resource African Languages Challenge](https://zindi.world/competitions/multilingual-health-question-answering-in-low-resource-african-languages-challenge).

## Objectif du défi

Le modèle devait produire une réponse exacte, complète et adaptée au contexte local dans
la langue de chaque question, en **akan, amharique, anglais, luganda ou swahili**.
Un tel système pourrait aider les agents de santé à préparer des explications dans la langue
de leurs patients.

Zindi a fourni **36 501 paires question-réponse** pour l’entraînement et la validation.
Les réponses de référence des **2 618 questions de test** sont restées masquées.

<details>
<summary>Fichiers, champs et codes langue-pays</summary>

| Fichier | Lignes | Champs |
|---|---:|---|
| `Train.csv` | 29 815 | `ID`, `input`, `output`, `subset` |
| `Val.csv` | 6 686 | `ID`, `input`, `output`, `subset` |
| `Test.csv` | 2 618 | `ID`, `input`, `subset` |

Chaque ligne contient un identifiant (`ID`), une question (`input`) et un couple
langue-pays (`subset`). Le champ `output` contient la réponse de référence lorsqu’elle est fournie.

La [fiche des données de Zindi](https://zindi.world/competitions/multilingual-health-question-answering-in-low-resource-african-languages-challenge/data) annonce neuf combinaisons langue-pays.
Huit sont documentées dans ce projet.

| Langue | Pays et codes |
|---|---|
| Akan | Ghana (`Aka_Gha`) |
| Amharique | Éthiopie (`Amh_Eth`) |
| Anglais | Éthiopie (`Eng_Eth`), Ghana (`Eng_Gha`), Kenya (`Eng_Ken`), Ouganda (`Eng_Uga`) |
| Luganda | Ouganda (`Lug_Uga`) |
| Swahili | Kenya (`Swa_Ken`) |

</details>

## Architecture

### 1. Fine-tuning supervisé de Llama avec LoRA

Pour spécialiser le modèle sur les questions de santé, nous avons utilisé les paires
de `Train.csv` et `Val.csv`. Chaque réponse de référence servait de cible d’apprentissage.
Avec **LoRA**, les poids du modèle de base restent fixes. Seuls les paramètres de
l’adaptateur sont entraînés.

```mermaid
flowchart LR
    L["Llama 3.1 8B Instruct"] --> T["Fine-tuning supervisé<br/>LoRA et TRL"]
    D["Paires question-réponse<br/>Train + Val"] --> T
    T --> M["Llama 3.1 8B<br/>+ adaptateur LoRA entraîné"]
```

### 2. Génération augmentée par la recherche (RAG)

Pour une question en anglais associée au Kenya, la recherche se limite aux exemples
kényans en anglais. **BGE-M3** convertit la question en vecteur. **FAISS** retrouve les
questions proches dans l’index du couple langue-pays et le **CrossEncoder** les reclasse
par pertinence.

Le modèle adapté reçoit la consigne système, la langue cible, les exemples retenus et la
nouvelle question. Chaque exemple comprend une question et sa réponse de référence.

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

Lors des essais par échantillonnage, environ 80 % des réponses en amharique contenaient
des caractères illisibles ou des fragments de la consigne. Nous avons donc retenu pour
cette langue un décodage déterministe qui choisit à chaque étape le token le plus probable.

<details>
<summary>Modèles et paramètres techniques</summary>

| Composant | Configuration |
|---|---|
| Modèle de base | `meta-llama/Llama-3.1-8B-Instruct` |
| Fine-tuning supervisé (SFT) | TRL, adaptateur LoRA de rang 16, α = 32 |
| Recherche multilingue | `BAAI/bge-m3`, vecteurs de 1 024 dimensions |
| Reclassement | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` |
| Échantillonnage hors amharique | Température de 0,4 |
| Génération par lots | Remplissage des séquences à gauche (`padding_side="left"`) |

Les premiers essais de recherche vectorielle utilisaient `all-MiniLM-L6-v2` (384 dimensions). Nous avons choisi
BGE-M3 pour mieux retrouver les reformulations en plusieurs langues, notamment en
amharique et en luganda.

</details>

## Résultats

La **soumission n° 18** a obtenu le meilleur score public du projet, **0,620**,
contre **0,497** pour le premier essai avec mT0-XXL et TF-IDF.

Avec BGE-M3 à la septième époque, le passage de trois à cinq exemples a apporté
**0,001 point** (essais 12 et 15). Le passage au décodage déterministe en amharique
a apporté **0,004 point** entre les deux dernières soumissions.

### Évaluation

Le [barème de Zindi](https://zindi.world/competitions/multilingual-health-question-answering-in-low-resource-african-languages-challenge) combine trois mesures.

| Mesure | Poids | Critère |
|---|---:|---|
| ROUGE-1 F1 | 37 % | Mots communs à la réponse générée et à la référence |
| ROUGE-L F1 | 37 % | Plus longue suite de mots commune aux deux réponses, dans le même ordre |
| LLM-as-a-Judge | 26 % | Exactitude des faits, couverture des informations attendues et qualité de la langue |

Le score public porte sur environ 30 % du jeu de test. Le [classement final](https://zindi.world/competitions/multilingual-health-question-answering-in-low-resource-african-languages-challenge/leaderboard)
repose sur les 70 % restants. Ces mesures ne suffisent pas à établir la fiabilité clinique du modèle.

## Enseignements des essais

**Format de la consigne.** Lors de la soumission n° 10, un écart entre les consignes
d’entraînement et de génération a coïncidé avec une note nulle du juge automatique, malgré un
ROUGE-L F1 proche de 0,51. Nous avons harmonisé les deux formats.

**Choix de l’époque.** Avec BGE-M3 et trois exemples, la perte de validation a continué
à baisser entre la septième et la dixième époque, tandis que le score public reculait
de 0,612 à 0,605. Nous avons retenu la septième époque pour comparer les tailles de contexte.

<details>
<summary>Approches écartées et piste à tester</summary>

- Renvoyer directement la réponse la plus proche à partir d’une similarité de 0,90
  a donné 0,513. La solution retenue utilise les exemples pour guider la génération.
- Les deux méthodes combinant Qwen 2.5 7B et Llama 3.1 8B ont obtenu au mieux 0,580.
  Llama avec LoRA et la même recherche a atteint 0,606.
- Nous avons écarté Llama 3.3 70B avec QLoRA. Au rythme observé
  d’environ 0,03 itération par seconde, cinq époques auraient demandé près de 57 heures.

L’analyse après la compétition suggère que cinq des huit groupes
langue-pays réutilisent souvent les mêmes réponses pour des questions reformulées.
Une expérience consisterait à y entraîner un modèle de recherche spécialisé et à garder
la génération pour l’akan au Ghana, l’anglais au Ghana et l’amharique en Éthiopie.
Cette stratégie n’a pas été évaluée dans les 18 soumissions.

</details>

## Ressources

[Bibliothèques utilisées](requirements.txt) · [Capture de la compétition pendant la revue des soumissions](docs/zindi_challenge_card.png)
