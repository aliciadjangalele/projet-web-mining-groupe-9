"""
Variables issues du texte des pages Wikipédia (lues à la date T) : TF-IDF, Doc2Vec, SBERT.

RÈGLE ANTI-FUITE : tout ce qui s'APPREND (vocabulaire, IDF, SVD, modèle Doc2Vec) l'est sur les
joueurs du jeu d'entraînement uniquement. Les joueurs de test sont ensuite seulement PROJETÉS
dans l'espace appris (transform / infer_vector). SBERT est pré-entraîné : rien à apprendre ici.
Le texte provient de la révision de la page juste avant T : aucune information postérieure.

Le découpage train/test est celui de la baseline : data/ids_train.csv et data/ids_test.csv.

Prétraitement (chaîne de l'exercice 6 du cours) : minuscules, tokens alphabétiques, retrait des
stopwords anglais, stemming de Porter. SBERT lit le texte BRUT (il a besoin des phrases entières).

Sorties (--sortie-dir, par défaut data/texte), à joindre sur player_id :
  - texte_tfidf_svd.csv   TF-IDF réduit par SVD (tfidf_svd_000 ...)
  - texte_doc2vec.csv     vecteurs Doc2Vec (d2v_000 ...)
  - texte_sbert.csv       embeddings SBERT moyennés sur des tronçons de la page (sbert_000 ...)
  - mots_distinctifs.csv  mots les plus associés aux valeurs hautes / basses (TRAIN seulement, description)

Exemples :
    python text_mining/variables_texte.py data/wiki_T_corrige.jsonl --table data/donnees_propres.csv --methodes tfidf,doc2vec,sbert
    python text_mining/variables_texte.py data/wiki_T_corrige.jsonl --essai 10 --methodes tfidf,doc2vec   # essai rapide
    python text_mining/variables_texte.py data/wiki_T_corrige.jsonl --essai 10 --methodes sbert           # télécharge SBERT (~90 Mo)
"""
import argparse
import json
import os
import re
import sys
import unicodedata
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from nltk.stem import PorterStemmer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer


# ----------------------------------------------------------------------------------------
# Lecture et découpage
# ----------------------------------------------------------------------------------------
def lire_textes(chemin, essai=None):
    """Lit le fichier des pages et garde celles au statut « ok » : player_id, texte, et les noms du joueur.

    `essai` : ne garder que les N premières pages, pour un test rapide."""
    lignes = []
    with open(chemin, encoding="utf-8") as f:
        for ligne in f:
            if ligne.strip():
                r = json.loads(ligne)
                if r["status"] == "ok":
                    lignes.append({"player_id": r["player_id"], "text": r["text"],
                                   "noms": f'{r.get("name", "")} {r.get("title", "")}'})
    df = pd.DataFrame(lignes).drop_duplicates("player_id", keep="last").reset_index(drop=True)
    return df.head(essai) if essai else df


def charger_split(dossier_data):
    """Renvoie qui est dans le train et qui est dans le test (colonnes player_id, jeu).

    On lit les deux listes écrites par la baseline, pour comparer les modèles sur les mêmes joueurs."""
    morceaux = [pd.read_csv(Path(dossier_data) / f"ids_{jeu}.csv")[["player_id"]].assign(jeu=jeu) for jeu in ("train", "test")]
    split = pd.concat(morceaux, ignore_index=True)
    assert split["player_id"].is_unique, "un joueur est à la fois dans le train et dans le test"
    print(f"Découpage de la baseline : {split['jeu'].value_counts().to_dict()}")
    return split


# ----------------------------------------------------------------------------------------
# Prétraitement (exercice 6 du cours)
# ----------------------------------------------------------------------------------------
def charger_stopwords():
    """Liste des mots anglais très courants (« the », « of », ...) à retirer. NLTK si possible, sinon scikit-learn."""
    try:
        import nltk
        from nltk.corpus import stopwords
        try:
            return set(stopwords.words("english")), "nltk"
        except LookupError:
            nltk.download("stopwords", quiet=True)
            return set(stopwords.words("english")), "nltk"
    except Exception:
        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
        print("NLTK indisponible ou sans données : liste de stopwords de scikit-learn utilisée à la place.")
        return set(ENGLISH_STOP_WORDS), "sklearn"


STOPWORDS, _ = charger_stopwords()
_stemmer = PorterStemmer()
# tokens faits de lettres, accents compris (« mbappé », « münchen ») : équivaut à word_tokenize + isalpha du cours
_TOKEN = re.compile(r"[^\W\d_]+")


@lru_cache(maxsize=None)
def _racine(mot):
    """Racine d'un mot (Porter) : « scored », « scoring » -> « score ». Le résultat est gardé en mémoire (lru_cache)."""
    return _stemmer.stem(mot)


def sans_accent(mot):
    """Retire les accents : « mbappé » -> « mbappe ». Sert à comparer deux écritures d'un même nom."""
    return "".join(c for c in unicodedata.normalize("NFKD", mot) if not unicodedata.combining(c))


def mots_du_nom(noms):
    """Mots du nom du joueur, sans la précision entre parenthèses du titre : « Dante (footballer) » -> {dante}."""
    return {sans_accent(t) for t in _TOKEN.findall(re.sub(r"\(.*?\)", " ", noms).lower())}


def pretraiter(texte, noms=""):
    """Minuscules -> mots -> sans stopwords ni mots d'1 lettre -> sans le nom du joueur -> racines (Porter).

    Le nom du joueur est retiré de SA page : la baseline exclut déjà la colonne `name`, car un nom identifie
    un joueur mais n'apprend rien d'utilisable pour les autres."""
    nom = mots_du_nom(noms)
    return [_racine(t) for t in _TOKEN.findall(texte.lower())
            if t not in STOPWORDS and len(t) > 1 and sans_accent(t) not in nom]


# ----------------------------------------------------------------------------------------
# TF-IDF + SVD
# ----------------------------------------------------------------------------------------
def variables_tfidf(docs, est_train, ids, n_svd, min_df, max_df, graine):
    """Transforme chaque page en `n_svd` nombres : TF-IDF, puis réduction par SVD.

    TF-IDF : un mot pèse lourd s'il est fréquent dans la page mais rare dans les autres pages.
    SVD : résume les milliers de colonnes de mots en une centaine de colonnes.
    Les deux sont appris sur le train seulement, puis appliqués à toutes les pages."""
    chaines = [" ".join(d) for d in docs]
    n_train = int(est_train.sum())
    if n_train * max_df < min_df:        # corpus minuscule (mode --essai) : les seuils de fréquence n'ont pas de sens
        print(f"Corpus d'entraînement trop petit ({n_train} pages) pour min_df={min_df} / max_df={max_df} : "
              "seuils désactivés (min_df=1, max_df=1.0). Normal en mode essai.")
        min_df, max_df = 1, 1.0
    tfidf = TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False, min_df=min_df, max_df=max_df)
    # fit_transform sur le train : apprend les mots et leur poids. transform sur tout : applique sans rien apprendre.
    X_train = tfidf.fit_transform([c for c, t in zip(chaines, est_train) if t])    # vocabulaire et IDF : train seulement
    X_tout = tfidf.transform(chaines)
    # La SVD ne peut pas donner plus de colonnes qu'il n'y a de mots ou de pages : on borne k.
    k = max(2, min(n_svd, X_train.shape[1] - 1, X_train.shape[0] - 1))
    svd = TruncatedSVD(n_components=k, random_state=graine).fit(X_train)            # SVD : train seulement
    Z = svd.transform(X_tout)
    print(f"TF-IDF : vocabulaire {X_train.shape[1]} termes (min_df={min_df}, max_df={max_df}), "
          f"SVD à {k} composantes ({100 * svd.explained_variance_ratio_.sum():.1f} % de variance)")
    return pd.DataFrame(Z, columns=[f"tfidf_svd_{i:03d}" for i in range(k)]).assign(player_id=ids)


# ----------------------------------------------------------------------------------------
# Doc2Vec
# ----------------------------------------------------------------------------------------
def entrainer_doc2vec(docs_train, dim, epochs, min_count, graine):
    """Apprend un modèle Doc2Vec : chaque page devient un point, les pages au vocabulaire proche sont voisines.

    workers=1 : un seul processus, sinon le résultat change d'une exécution à l'autre."""
    from gensim.models.doc2vec import Doc2Vec, TaggedDocument
    corpus = [TaggedDocument(words=d, tags=[i]) for i, d in enumerate(docs_train)]
    return Doc2Vec(corpus, vector_size=dim, min_count=min_count, epochs=epochs, seed=graine, workers=1)


def variables_doc2vec(docs, est_train, ids, dim, epochs, min_count, graine, stabilite):
    """Apprend Doc2Vec sur les pages du train, puis calcule un vecteur de `dim` nombres pour chaque page."""
    modele = entrainer_doc2vec([d for d, t in zip(docs, est_train) if t], dim, epochs, min_count, graine)
    # Même procédure pour train et test (infer_vector) : évite que les vecteurs d'entraînement soient
    # « appris » et ceux de test « inférés », ce qui créerait une différence de distribution.
    V = np.vstack([modele.infer_vector(d, epochs=epochs) for d in docs])
    print(f"Doc2Vec : modèle appris sur {int(est_train.sum())} pages d'entraînement, vecteurs de dimension {dim}")
    if stabilite:
        mesurer_stabilite(docs, V, dim, epochs, min_count, graine, est_train)
    return pd.DataFrame(V, columns=[f"d2v_{i:03d}" for i in range(dim)]).assign(player_id=ids)


def mesurer_stabilite(docs, V1, dim, epochs, min_count, graine, est_train):
    """Question du cours : les similarités changent-elles si on change la graine ? (corrélation de Spearman)"""
    from scipy.stats import spearmanr
    autre = entrainer_doc2vec([d for d, t in zip(docs, est_train) if t], dim, epochs, min_count, graine + 1)
    V2 = np.vstack([autre.infer_vector(d, epochs=epochs) for d in docs])
    n = min(200, len(docs))
    idx = np.random.default_rng(graine).choice(len(docs), n, replace=False)

    def cos(V):
        """Similarités cosinus entre toutes les paires de pages tirées au sort (chaque paire une seule fois)."""
        # On ramène chaque vecteur à une longueur de 1 : le produit de deux vecteurs est alors leur cosinus.
        W = V[idx] / np.linalg.norm(V[idx], axis=1, keepdims=True)
        return (W @ W.T)[np.triu_indices(n, 1)]
    # Proche de 1 : les deux modèles classent les paires de pages dans le même ordre, donc Doc2Vec est stable.
    rho = spearmanr(cos(V1), cos(V2)).correlation
    print(f"Stabilité Doc2Vec (graine {graine} vs {graine + 1}, {n} pages) : corrélation de Spearman des similarités = {rho:.3f}")


# ----------------------------------------------------------------------------------------
# SBERT (texte brut, découpé en tronçons car le modèle lit ~256 tokens au maximum)
# ----------------------------------------------------------------------------------------
def tronconner(texte, mots_par_troncon, max_troncons):
    """Coupe un texte en morceaux de `mots_par_troncon` mots et garde les `max_troncons` premiers."""
    mots = texte.split()
    troncons = [" ".join(mots[i:i + mots_par_troncon]) for i in range(0, max(len(mots), 1), mots_par_troncon)]
    return troncons[:max_troncons]


def variables_sbert(textes, ids, modele, mots_par_troncon=150, max_troncons=6, batch_size=64):
    """Embedding d'une page = moyenne des embeddings de ses tronçons (jusqu'à max_troncons)."""
    # Tous les tronçons sont mis dans une seule liste (plus rapide à encoder) ;
    # `appartenance` retient de quelle page vient chacun.
    tous, appartenance = [], []
    for i, t in enumerate(textes):
        for troncon in tronconner(t, mots_par_troncon, max_troncons):
            tous.append(troncon)
            appartenance.append(i)
    appartenance = np.array(appartenance)
    print(f"SBERT : {len(textes)} pages -> {len(tous)} tronçons de {mots_par_troncon} mots (max {max_troncons} par page)")
    E = np.asarray(modele.encode(tous, batch_size=batch_size, show_progress_bar=True))
    # Une page = la moyenne des vecteurs de ses tronçons.
    moy = np.vstack([E[appartenance == i].mean(axis=0) for i in range(len(textes))])
    return pd.DataFrame(moy, columns=[f"sbert_{i:03d}" for i in range(moy.shape[1])]).assign(player_id=ids)


# ----------------------------------------------------------------------------------------
# Description : mots distinctifs (log-odds, exercice 10a du cours), TRAIN seulement
# ----------------------------------------------------------------------------------------
def mots_distinctifs(docs_train, y_train, n_mots=30):
    """Compare le vocabulaire du tiers supérieur et du tiers inférieur des valeurs (train seulement)."""
    bas, haut = np.quantile(y_train, [1 / 3, 2 / 3])
    # binary=True : on compte les PAGES qui contiennent le mot, pas ses répétitions (une page très longue ne domine plus)
    cv = CountVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False, min_df=20, binary=True)
    M = cv.fit_transform([" ".join(d) for d in docs_train])
    mots = np.array(cv.get_feature_names_out())
    pos = np.asarray(M[y_train >= haut].sum(axis=0)).ravel()
    neg = np.asarray(M[y_train <= bas].sum(axis=0)).ravel()
    # Log-odds : compare la part de pages qui contiennent le mot chez les joueurs chers et chez les moins chers.
    # > 0 : mot typique des valeurs hautes ; < 0 : des valeurs basses. Le +1 / +2 évite de diviser par zéro.
    lo = np.log((pos + 1) / ((y_train >= haut).sum() + 2)) - np.log((neg + 1) / ((y_train <= bas).sum() + 2))
    ordre = lo.argsort()
    return pd.concat([pd.DataFrame({"groupe": "valeurs hautes", "mot": mots[ordre[::-1][:n_mots]], "pages_hautes": pos[ordre[::-1][:n_mots]], "pages_basses": neg[ordre[::-1][:n_mots]], "log_odds": lo[ordre[::-1][:n_mots]]}),
                      pd.DataFrame({"groupe": "valeurs basses", "mot": mots[ordre[:n_mots]], "pages_hautes": pos[ordre[:n_mots]], "pages_basses": neg[ordre[:n_mots]], "log_odds": lo[ordre[:n_mots]]})])


# ----------------------------------------------------------------------------------------
def main():
    """Enchaîne : lecture, découpage train/test, nettoyage des mots, puis les méthodes demandées (--methodes)."""
    # Doc2Vec n'est reproductible que si le hachage de Python est fixé : on relance le script avec PYTHONHASHSEED=0.
    if os.environ.get("PYTHONHASHSEED") != "0":
        os.environ["PYTHONHASHSEED"] = "0"
        os.execv(sys.executable, [sys.executable] + sys.argv)

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jsonl", help="data/wiki_T.jsonl")
    ap.add_argument("--table", default=None, help="data/donnees_propres.csv (pour la description des mots distinctifs)")
    ap.add_argument("--data", default="data", help="dossier qui contient ids_train.csv et ids_test.csv (écrits par la baseline)")
    ap.add_argument("--sortie-dir", default="data/texte")
    ap.add_argument("--methodes", default="tfidf,doc2vec", help="liste parmi tfidf,doc2vec,sbert")
    ap.add_argument("--essai", type=int, default=None, help="ne traiter que les N premières pages")
    ap.add_argument("--n-svd", type=int, default=100)
    ap.add_argument("--min-df", type=int, default=5)
    ap.add_argument("--max-df", type=float, default=0.5)
    ap.add_argument("--doc2vec-dim", type=int, default=100)
    ap.add_argument("--doc2vec-epochs", type=int, default=40)
    ap.add_argument("--doc2vec-min-count", type=int, default=5)
    ap.add_argument("--stabilite", action="store_true", help="mesurer la stabilité de Doc2Vec selon la graine")
    ap.add_argument("--sbert-modele", default="all-MiniLM-L6-v2")
    ap.add_argument("--sbert-max-troncons", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    if a.essai and a.sortie_dir == "data/texte":
        a.sortie_dir = "data/texte_essai"          # un essai n'écrase pas les sorties du calcul complet
    dossier = Path(a.sortie_dir)
    dossier.mkdir(parents=True, exist_ok=True)
    methodes = [m.strip() for m in a.methodes.split(",") if m.strip()]

    pages = lire_textes(a.jsonl, a.essai)
    split = charger_split(a.data)
    # On ajoute à chaque page « train » ou « test ». Une page absente du découpage est signalée et ignorée.
    pages = pages.merge(split, on="player_id", how="left")
    manquants = pages["jeu"].isna().sum()
    if manquants:
        print(f"{manquants} pages absentes du découpage : ignorées.")
        pages = pages[pages["jeu"].notna()].reset_index(drop=True)
    est_train = (pages["jeu"] == "train").to_numpy()
    ids = pages["player_id"].to_numpy()
    print(f"{len(pages)} pages | train : {est_train.sum()} | test : {(~est_train).sum()}")

    print("Prétraitement (minuscules, stopwords, stemming de Porter) ...")
    # Nettoyage pour TF-IDF et Doc2Vec. SBERT, plus bas, reçoit le texte brut.
    docs = [pretraiter(t, n) for t, n in zip(pages["text"], pages["noms"])]
    longueurs = np.array([len(d) for d in docs])
    print(f"Tokens par page : médiane {int(np.median(longueurs))}, min {longueurs.min()}, max {longueurs.max()} | pages vides : {(longueurs == 0).sum()}")

    if "tfidf" in methodes:
        variables_tfidf(docs, est_train, ids, a.n_svd, a.min_df, a.max_df, a.seed).to_csv(dossier / "texte_tfidf_svd.csv", index=False)
    if "doc2vec" in methodes:
        variables_doc2vec(docs, est_train, ids, a.doc2vec_dim, a.doc2vec_epochs, a.doc2vec_min_count, a.seed, a.stabilite)\
            .to_csv(dossier / "texte_doc2vec.csv", index=False)
    if "sbert" in methodes:
        from sentence_transformers import SentenceTransformer
        modele = SentenceTransformer(a.sbert_modele)
        print(f"SBERT : {a.sbert_modele}, longueur maximale lue par le modèle = {modele.max_seq_length} tokens")
        variables_sbert(pages["text"].tolist(), ids, modele, max_troncons=a.sbert_max_troncons)\
            .to_csv(dossier / "texte_sbert.csv", index=False)

    # Description seulement : les mots typiques des joueurs chers et moins chers. On regarde la cible, donc
    # uniquement sur le train, et le résultat ne sert jamais de variable au modèle.
    if a.table and Path(a.table).exists():
        table = pd.read_csv(a.table)
        if "log_valeur_cible" in table.columns:
            y = pages[["player_id"]].merge(table[["player_id", "log_valeur_cible"]], on="player_id", how="left")["log_valeur_cible"].to_numpy()
            ok = est_train & ~np.isnan(y)
            if ok.sum() > 30:
                md = mots_distinctifs([d for d, o in zip(docs, ok) if o], y[ok])
                md.to_csv(dossier / "mots_distinctifs.csv", index=False)
                print("Mots distinctifs (train) — hautes valeurs :", ", ".join(md[md.groupe == "valeurs hautes"]["mot"].head(10)))
                print("Mots distinctifs (train) — basses valeurs  :", ", ".join(md[md.groupe == "valeurs basses"]["mot"].head(10)))
    print("Terminé. Fichiers dans", dossier)


if __name__ == "__main__":
    main()
