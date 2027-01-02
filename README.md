# Prédire la valeur marchande d'un joueur de football avec l'information du web

Projet du cours **MLSMM2153 Web Mining** (2026-2027), **groupe 9** : Fabri Jordan, Singh Thibault, Djangalele-Makaya Alicia.

Ce dépôt contient le code de notre projet. La méthode et les résultats sont expliqués dans notre rapport, remis séparément. Ce README explique comment reproduire les résultats et retrouver les principales étapes de notre travail.

---

## Le projet en quelques mots

Nous cherchons à savoir si les informations disponibles sur Wikipédia (texte, liens et consultations) permettent d'améliorer la prédiction de la valeur marchande des joueurs de football.

Les données de départ proviennent du jeu *Football Data from Transfermarkt* (Kaggle). Les pages Wikipédia utilisées sont celles de leur dernière version avant le 1er juin 2025.

Le résultat principal est une diminution du RMSE de 0,6259 à 0,6085 avec le modèle enrichi, soit un gain de 2,8 % par rapport à la baseline.

---

## Contenu du dépôt

```text
notebooks/
  01_exploration.ipynb       Construction de la table de base à partir des données Kaggle
  02_baseline.ipynb          Baseline : RidgeCV, forêt aléatoire et références naïves

scraping/                    Collecte Wikipédia (déjà effectuée)
text_mining/
  variables_texte.py         TF-IDF, Doc2Vec, SBERT
  fine_tune_bert.py          Ajustement de BERT (déjà exécuté)

link_analysis/
  graphe_liens.py            Construction des graphes et variables associées

analyse/
  modele_enrichi.py          Ablation en validation croisée et test final

data/                        Données propres, découpage train/test et résultats
requirements.txt             Bibliothèques utilisées (Python 3.12)
```

Les résultats de BERT sont déjà présents dans `data/fine_tuning_bert/`. Il n'est donc pas nécessaire de relancer son entraînement pour reproduire le test final.

Le notebook `01_exploration.ipynb` lit les fichiers bruts de Kaggle, qui ne sont pas dans le dépôt (voir « Les données » plus bas). Il n'est pas nécessaire pour reproduire nos résultats : son résultat, `data/donnees_propres.csv`, est déjà fourni.

---

## Reproduire les résultats

Toutes les commandes ci-dessous sont à lancer depuis le dossier principal du projet.

### Les étapes à suivre

| Étape | Opération | Durée | Obligatoire |
|---|---|---|---|
| 0 | Installer les bibliothèques | quelques minutes | Oui |
| 1 | Décompresser les pages Wikipédia et les liens | quelques secondes | Oui |
| 2 | Construire le graphe | environ 2 minutes | Oui |
| 3 | Calculer les variables de texte | 10 à 30 minutes | Non |
| 4 | Refaire l'ablation en validation croisée | quelques minutes | Non |
| 5 | Refaire le test final | quelques secondes | Oui |

Les étapes 3 et 4 servent principalement à retrouver l'ensemble des comparaisons du rapport. Le test final utilise les résultats de BERT déjà fournis et ne nécessite donc pas de recalculer les variables TF-IDF, Doc2Vec et SBERT.

On a vérifié la reproductibilité sur un clone neuf du dépôt : les étapes 2 et 5 ainsi que le notebook `02_baseline.ipynb` redonnent les résultats du rapport.

### 0. Installer l'environnement

```bash
git clone https://github.com/aliciadjangalele/projet-web-mining-groupe-9.git
cd projet-web-mining-groupe-9

python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate

pip install -r requirements.txt
```

### 1. Décompresser les pages Wikipédia

Les fichiers sont fournis au format `.gz`. Il faut les décompresser avant de lancer les scripts.

```bash
python -m gzip -d data/wiki_T_corrige.jsonl.gz
python -m gzip -d data/wiki_T_liens_corrige.jsonl.gz
```

Les fichiers `.gz` restent en place. Les fichiers `.jsonl` décompressés ne sont pas envoyés sur GitHub : ils sont exclus par `.gitignore`.

### 2. Construire le graphe de liens

```bash
python link_analysis/graphe_liens.py data/wiki_T_corrige.jsonl --table data/donnees_propres.csv --liens data/wiki_T_liens_corrige.jsonl --redirections data/redirections.csv
```

**Résultats attendus :**

- 5 013 joueurs avec une page Wikipédia ;
- 4 978 arêtes dans le graphe dirigé ;
- 265 729 arêtes dans la projection.

Le script crée le dossier `data/graphe/` et y écrit les fichiers suivants :

| Fichier | Contenu |
|---|---|
| `graphe_features.csv` | 13 variables du graphe par joueur |
| `diagnostic_seuils.csv` | Diagnostic des seuils utilisés |
| `hubs_retires.csv` | Pages trop fréquentes retirées |
| `projection.gexf` | Graphe à ouvrir dans Gephi |
| `noeuds.csv` | Informations sur les nœuds |
| `aretes.csv` | Informations sur les arêtes |

**Attention à l'option `--liens` :** elle permet d'utiliser les liens Wikipédia tels qu'ils existaient à la date T, afin d'éviter d'introduire des informations postérieures.

### 3. Calculer les variables de texte (facultatif)

Cette étape est nécessaire uniquement pour refaire les comparaisons TF-IDF, Doc2Vec et SBERT de l'ablation. Le modèle final n'en a pas besoin.

Commencer par télécharger les stopwords de NLTK :

```bash
python -m nltk.downloader stopwords
```

Puis lancer le calcul :

```bash
python text_mining/variables_texte.py data/wiki_T_corrige.jsonl --table data/donnees_propres.csv --methodes tfidf,doc2vec,sbert
```

**Résultat attendu :** un vocabulaire TF-IDF de 6 783 termes, après racinisation, présents dans au moins 5 documents.

Si le nombre est différent, vérifier d'abord que les stopwords de NLTK ont bien été téléchargés. Sans eux, le script utilise une autre liste de mots vides.

SBERT télécharge un modèle d'environ 90 Mo lors de son premier lancement. L'option `--essai 10` permet de tester le script sur 10 pages avant de traiter l'ensemble des données.

### 4. Refaire l'ablation en validation croisée (facultatif)

Deux commandes sont disponibles :

```bash
python analyse/modele_enrichi.py --modeles ridge_cv,rf
```

Compare la baseline avec les différents enrichissements, pour RidgeCV et la forêt aléatoire.

```bash
python analyse/modele_enrichi.py --modeles ridge_cv --sans-valeur
```

Refait l'analyse sans inclure la valeur passée du joueur.

**Résultats attendus avec RidgeCV :**

| Modèle | RMSE en validation croisée |
|---|---:|
| Baseline | 0,6042 |
| BERT | 0,5941 |
| Consultations Wikipédia | 0,5908 |
| BERT + consultations | 0,5848 |
| Modèle final | 0,5855 |

**Attention :** si l'étape 3 n'a pas été exécutée, l'ablation compare uniquement les jeux de variables disponibles. Elle réécrit alors `data/resultats/ablation_cv.csv` avec moins de lignes.

Le fichier complet est déjà présent dans le dépôt. Pour retrouver les résultats d'origine :

```bash
git restore data/resultats/
```

### 5. Refaire le test final

```bash
python analyse/modele_enrichi.py --test ridge_cv "+ bert_ft + vues + graphe"
```

**Résultats attendus sur les 1 050 joueurs du test :**

| Indicateur | Résultat |
|---|---:|
| Valeur inchangée (référence naïve) | 0,7761 |
| Baseline | 0,6259 |
| Modèle enrichi | **0,6085** |
| Gain de RMSE | 0,0174 (2,8 %) |
| IC bootstrap à 95 % | [0,0038 ; 0,0317] |

Le modèle enrichi combine les variables de base, BERT ajusté, les consultations Wikipédia et les variables du graphe.

Cette étape ne nécessite pas d'avoir exécuté l'étape 3 : les résultats de BERT et des consultations sont déjà fournis dans le dépôt.

---

## Quelques points à connaître avant de lancer les scripts

- Sans l'étape 2, le test final s'arrête avec le message « jeu inconnu » : les variables du graphe doivent être recréées avant de lancer le modèle.
- Ridge redonne les mêmes résultats. Ceux de la forêt aléatoire peuvent légèrement varier selon l'ordinateur et les versions des bibliothèques.
- Les étapes 4 et 5 réécrivent certains fichiers dans `data/resultats/`. Pour retrouver les fichiers d'origine du dépôt, utiliser `git restore data/resultats/`.
- Il n'est pas nécessaire de relancer le scraping (`scraping/`) : les pages Wikipédia collectées sont déjà fournies. Il ne faut pas non plus lancer `scraping/corriger_jointure.py` : ce script nécessite `data/wiki_T.jsonl`, absent du dépôt, et pourrait écraser les pages décompressées.
- Aucune clé d'accès n'est nécessaire pour exécuter les scripts.

---

## Les données

### Ce qui est fourni

Le dépôt contient déjà :

- la table propre `data/donnees_propres.csv` ;
- le découpage train/test (`ids_train.csv` et `ids_test.csv`) ;
- les pages Wikipédia collectées à la date T, au format `.gz` ;
- les résultats de BERT ajusté ;
- les variables de consultations Wikipédia ;
- les résultats des modèles dans `data/resultats/`.

### Ce qui n'est pas fourni

| Fichiers ou dossiers | Comment les obtenir |
|---|---|
| Fichiers `.jsonl` décompressés | Étape 1 |
| `data/graphe/` | Étape 2 |
| `data/texte/` | Étape 3 |
| Données brutes Kaggle | Téléchargement depuis Kaggle |

### Relancer le notebook `01_exploration.ipynb`

Ce notebook construit la table de base à partir du jeu de données Kaggle *Football Data from Transfermarkt*.

Les fichiers bruts ne sont pas inclus dans le dépôt. Pour relancer le notebook, il faut télécharger les quatre fichiers suivants sur Kaggle et les placer dans un dossier `data_brute/` dans le dossier principal du projet :

```text
data_brute/
  players.csv
  player_valuations.csv
  appearances.csv
  clubs.csv
```

Le résultat du notebook, `data/donnees_propres.csv`, est déjà fourni. Il n'est donc pas nécessaire de refaire cette étape pour reproduire les autres résultats.

---

## Visualiser le graphe avec Gephi

Le fichier `projection.gexf` est créé à l'étape 2 dans `data/graphe/`.

Il suffit de l'ouvrir dans Gephi pour explorer les relations entre les joueurs.

La figure présentée dans le rapport (`link_analysis/graphe_joueurs.png`) utilise uniquement les joueurs reliés par au moins 10 pages partagées. Les couleurs représentent les communautés détectées avec Louvain et la disposition est réalisée avec ForceAtlas2.