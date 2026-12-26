"""
Modèle enrichi et ablation : la baseline (notebooks/02_baseline.ipynb) + variables web.

TOUTES CHOSES ÉGALES : mêmes joueurs, même découpage (ids_train.csv / ids_test.csv), mêmes 5 blocs,
même préparation, mêmes algorithmes et réglages que la baseline. Seul le jeu de variables change.

Étape 1 (par défaut) : validation croisée sur le TRAIN. Sert à comparer et à CHOISIR.
Étape 2 (--test MODELE JEU) : évaluation finale sur le TEST, une seule fois, une fois le choix fait.

Algorithmes : rf (Random Forest, 200 arbres), ridge (alpha=1, comme la baseline) et ridge_cv (alpha choisi
dans la même grille pour tous les jeux de variables : avec 100 à 400 colonnes de plus, alpha=1 peut être trop faible).

Joueurs sans page Wikipédia : gardés (mêmes joueurs que la baseline). Leurs variables web sont remplies par
la médiane, et l'indicatrice « a_une_page » les signale. Le jeu « + a_une_page » est un témoin : il mesure
ce qu'apporte la seule EXISTENCE d'une page, sans son contenu.

    python analyse/modele_enrichi.py
    python analyse/modele_enrichi.py --test ridge_cv "+ bert_ft + vues + graphe"
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Copié de la baseline : à garder identique
A_EXCLURE = ["valeur_cible", "log_valeur_cible", "valeur_avant_T", "name", "date_of_birth", "club_id_T", "club_T"]
TEXTES = {"tfidf": "texte_tfidf_svd.csv", "doc2vec": "texte_doc2vec.csv",
          "sbert": "texte_sbert.csv", "bert_ft": "texte_bert_ft.csv"}


def rmse(y, p):
    """Erreur typique : racine de la moyenne des erreurs au carré. Ici sur le log de la valeur."""
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def charger(data, dossier_texte, dossier_graphe):
    """Lit la table propre, les blocs de variables web disponibles et le découpage train/test.

    Renvoie X (variables de la baseline), y (cible), blocs {nom: tableau}, ids_train, ids_test.
    Les assert arrêtent le script si un joueur est en double, si la cible s'est glissée dans les variables,
    ou si un joueur est à la fois dans le train et dans le test."""
    base = pd.read_csv(data / "donnees_propres.csv", index_col="player_id")
    y = base["log_valeur_cible"]
    X = base.drop(columns=A_EXCLURE)
    blocs = {}
    for nom, fichier in TEXTES.items():
        dossier = data / "fine_tuning_bert" if nom == "bert_ft" else dossier_texte     # les notes de BERT ont leur dossier
        if (dossier / fichier).exists():
            blocs[nom] = pd.read_csv(dossier / fichier, index_col="player_id")
    if (dossier_graphe / "graphe_features.csv").exists():
        blocs["graphe"] = pd.read_csv(dossier_graphe / "graphe_features.csv", index_col="player_id")
    if (data / "consultations_variables.csv").exists():
        blocs["vues"] = pd.read_csv(data / "consultations_variables.csv", index_col="player_id")
    for nom, b in blocs.items():
        assert b.index.is_unique, f"{nom} : player_id en double"
        assert not any("cible" in c for c in b.columns), f"{nom} contient la cible !"
        print(f"  {nom:8s} {b.shape[1]:4d} variables, {b.index.isin(X.index).sum()} joueurs sur {len(X)}")
    ids_train = pd.read_csv(data / "ids_train.csv")["player_id"]
    ids_test = pd.read_csv(data / "ids_test.csv")["player_id"]
    assert not set(ids_train) & set(ids_test)
    return X, y, blocs, ids_train, ids_test


def jeux_de_variables(X, blocs):
    """nom du jeu -> tableau de variables (jointure à gauche : aucun joueur perdu)."""
    jeux = {"baseline": X}
    if not blocs:
        return jeux
    # Témoin : la baseline + « a une page ou non ». Tous les jeux web partent de lui, et on voit ainsi
    # si le gain vient du contenu de la page ou seulement de son existence.
    avec_page = set().union(*[set(b.index) for b in blocs.values()])
    temoin = X.assign(a_une_page=X.index.isin(avec_page).astype(int))
    jeux["+ a_une_page"] = temoin
    textes = [n for n in blocs if n not in ("graphe", "vues")]
    for n in textes:
        jeux[f"+ {n}"] = temoin.join(blocs[n])
    if "graphe" in blocs:
        jeux["+ graphe"] = temoin.join(blocs["graphe"])
        for n in textes:
            jeux[f"+ {n} + graphe"] = temoin.join(blocs[n]).join(blocs["graphe"])
    if "vues" in blocs:
        jeux["+ vues"] = temoin.join(blocs["vues"])
        if "bert_ft" in blocs:
            jeux["+ bert_ft + vues"] = temoin.join(blocs["bert_ft"]).join(blocs["vues"])
            # Modèle final : texte (BERT) + attention du public (vues) + mesures du graphe, demandées par les consignes
            if "graphe" in blocs:
                jeux["+ bert_ft + vues + graphe"] = jeux["+ bert_ft + vues"].join(blocs["graphe"])
    return jeux


def construire(modele, X):
    """Même recette que la baseline."""
    nombres = X.select_dtypes(include="number").columns.tolist()
    categories = X.select_dtypes(exclude="number").columns.tolist()
    # Nombres : trous remplis par la médiane, puis mise à la même échelle.
    # Textes (poste, championnat...) : une colonne 0/1 par catégorie ; moins de 30 joueurs -> regroupées.
    # Tout est dans le Pipeline : médianes et échelles sont apprises sur les blocs d'apprentissage seulement.
    preparation = ColumnTransformer([
        ("nombres", Pipeline([("remplir", SimpleImputer(strategy="median")), ("echelle", StandardScaler())]), nombres),
        ("textes", Pipeline([("remplir", SimpleImputer(strategy="constant", fill_value="inconnu")),
                             ("zero_un", OneHotEncoder(handle_unknown="ignore", min_frequency=30))]), categories)])
    # alpha règle à quel point Ridge se méfie des variables : plus il est grand, plus les coefficients sont petits.
    # ridge_cv essaie 25 valeurs, de 0,1 à 100 000, et garde la meilleure.
    algo = {"rf": lambda: RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
            "ridge": lambda: Ridge(alpha=1.0),
            "ridge_cv": lambda: RidgeCV(alphas=np.logspace(-1, 5, 25))}[modele]()
    return Pipeline([("preparation", preparation), ("modele", algo)])


def validation_croisee(jeux, y, ids_train, modeles, sortie, reference=None):
    """Compare tous les jeux de variables sur le train, avec 5 blocs. Le test n'est pas utilisé.

    On regarde deux choses : le gain moyen, et dans combien de blocs sur 5 il est positif. Un gain présent
    dans un seul bloc peut être dû au hasard. `reference` : mesurer aussi le gain par rapport à ce jeu."""
    kf = KFold(n_splits=5, shuffle=True, random_state=42)          # les mêmes blocs que la baseline
    y_tr = y.loc[ids_train]
    lignes = []
    for m in modeles:
        ref, notes = None, {}
        for nom, X in jeux.items():
            t0, X_tr = time.time(), X.loc[ids_train]
            # Pour chaque bloc : apprendre sur les 4 autres (a), prédire celui-ci (v), mesurer l'erreur.
            scores = np.array([rmse(y_tr.iloc[v], construire(m, X_tr).fit(X_tr.iloc[a], y_tr.iloc[a]).predict(X_tr.iloc[v]))
                               for a, v in kf.split(X_tr)])
            # Le premier jeu est la baseline : il sert de point de comparaison à tous les suivants.
            ref = scores if ref is None else ref
            notes[nom] = scores
            gain = ref - scores                                    # > 0 : mieux que la baseline, bloc par bloc
            lignes.append({"modele": m, "jeu": nom, "nb_variables": X.shape[1], "rmse_cv": scores.mean(),
                           "ecart_type": scores.std(), "gain_vs_baseline": gain.mean(),
                           "gain_%": 100 * gain.mean() / ref.mean(), "blocs_ameliores": f"{(gain > 0).sum()}/5"})
            print(f"  {m:9s} {nom:22s} RMSE {scores.mean():.4f} (± {scores.std():.4f})  gain {gain.mean():+.4f}  "
                  f"blocs améliorés {(gain > 0).sum()}/5  [{time.time() - t0:.0f} s]", flush=True)
        if reference:
            print(f"  --- {m} : par rapport à « {reference} »")
            for nom in notes:
                if nom != reference and reference in nom:
                    g = notes[reference] - notes[nom]
                    print(f"      {nom:22s} gain {g.mean():+.4f}  blocs améliorés {(g > 0).sum()}/5")
    res = pd.DataFrame(lignes)
    res.to_csv(sortie / "ablation_cv.csv", index=False)
    print(f"\nÉcrit : {sortie / 'ablation_cv.csv'}")


def evaluer_test(jeux, blocs, y, ids_train, ids_test, modele, nom, sortie, B=5000):
    """Évaluation finale sur le test : baseline contre modèle choisi. À lancer UNE SEULE FOIS.

    Choisir d'après le test le rendrait trop optimiste : le choix se fait avant, en validation croisée."""
    y_tr, y_te = y.loc[ids_train], y.loc[ids_test].to_numpy()
    pred, ajustes = {}, {}
    for j in dict.fromkeys(["baseline", nom]):
        ajustes[j] = construire(modele, jeux[j]).fit(jeux[j].loc[ids_train], y_tr)
        pred[j] = ajustes[j].predict(jeux[j].loc[ids_test])
    # Prédiction la plus simple possible : la valeur ne change pas depuis T.
    naif = jeux["baseline"].loc[ids_test, "log_valeur_avant_T"].to_numpy()
    print(f"\nTEST ({len(y_te)} joueurs), algorithme {modele}")
    print(f"  valeur inchangée : RMSE {rmse(y_te, naif):.4f}")
    for j, p in pred.items():
        print(f"  {j:22s} : RMSE {rmse(y_te, p):.4f}")
    # Bootstrap apparié : on retire les mêmes joueurs pour les deux modèles
    rng = np.random.default_rng(42)
    e0, e1 = (y_te - pred["baseline"]) ** 2, (y_te - pred[nom]) ** 2
    idx = rng.integers(0, len(y_te), (B, len(y_te)))
    # On refait 5 000 fois le calcul du gain sur des joueurs tirés au sort avec remise.
    # Si 95 % des gains obtenus sont du même côté de zéro, le gain n'est probablement pas dû au hasard.
    d = np.sqrt(e0[idx].mean(1)) - np.sqrt(e1[idx].mean(1))
    bas, haut = np.percentile(d, [2.5, 97.5])
    print(f"  gain {rmse(y_te, pred['baseline']) - rmse(y_te, pred[nom]):+.4f}, IC 95 % [{bas:+.4f} ; {haut:+.4f}]"
          f" -> {'significatif' if bas > 0 or haut < 0 else 'non distinguable de zéro'}")
    pd.DataFrame({"player_id": list(ids_test), "y": y_te, "naif": naif, **pred}).to_csv(sortie / "predictions_test.csv", index=False)

    # Importance par GROUPE : on mélange toutes les colonnes d'un groupe ensemble et on mesure la perte
    X_te = jeux[nom].loc[ids_test]
    groupes = {"valeur passée": [c for c in X_te if c.startswith(("valeur_", "log_valeur", "nb_valeurs"))]}
    for b in blocs:
        if f"+ {b}" in nom:
            groupes[b] = list(blocs[b].columns)
    groupes["autres variables Kaggle"] = [c for c in jeux["baseline"] if c not in groupes["valeur passée"]]
    print("  Importance par groupe (hausse du RMSE quand on mélange le groupe, 20 répétitions) :")
    imp = []
    for g, cols in groupes.items():
        h = []
        for _ in range(20):
            Xp, perm = X_te.copy(), rng.permutation(len(X_te))
            # On donne à chaque joueur les valeurs d'un autre pour ce groupe : si l'erreur monte, le groupe était utile.
            Xp[cols] = X_te[cols].iloc[perm].set_axis(X_te.index)
            h.append(rmse(y_te, ajustes[nom].predict(Xp)) - rmse(y_te, pred[nom]))
        imp.append({"groupe": g, "hausse_rmse": np.mean(h), "ecart_type": np.std(h)})
        print(f"    {g:26s} {np.mean(h):+.4f} (± {np.std(h):.4f})")
    pd.DataFrame(imp).to_csv(sortie / "importance_groupes.csv", index=False)


def main():
    """Lit les options, puis lance la validation croisée (par défaut) ou l'évaluation finale (--test)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--texte", type=Path, default=Path("data/texte"))
    ap.add_argument("--graphe", type=Path, default=Path("data/graphe"))
    ap.add_argument("--sortie", type=Path, default=Path("data/resultats"))
    ap.add_argument("--modeles", default="ridge,ridge_cv,rf")
    ap.add_argument("--sans-valeur", action="store_true",
                    help="analyse complémentaire : retire la valeur passée du joueur (le web contient-il un signal ?)")
    ap.add_argument("--jeux", help="ne comparer que ces jeux, séparés par des virgules (la baseline est toujours incluse)")
    ap.add_argument("--reference", help="mesurer aussi le gain par rapport à ce jeu, par exemple \"+ bert_ft\"")
    ap.add_argument("--test", nargs=2, metavar=("MODELE", "JEU"), help="évaluation finale, une seule fois")
    a = ap.parse_args()
    if a.sans_valeur and a.test:
        ap.error("--sans-valeur sert à expliquer, pas à l'évaluation finale")
    if a.sans_valeur:
        a.sortie = a.sortie / "sans_valeur"         # ne pas écraser la comparaison principale
    a.sortie.mkdir(parents=True, exist_ok=True)
    print("Variables web trouvées :")
    X, y, blocs, ids_train, ids_test = charger(a.data, a.texte, a.graphe)
    if a.sans_valeur:
        retirees = [c for c in X if c.startswith(("valeur_", "log_valeur", "nb_valeurs"))]
        X = X.drop(columns=retirees)
        print("Colonnes retirées :", ", ".join(retirees))
    jeux = jeux_de_variables(X, blocs)
    if a.test:
        modele, nom = a.test
        if nom not in jeux:
            ap.error(f"jeu inconnu : {nom!r}. Disponibles : {list(jeux)}")
        evaluer_test(jeux, blocs, y, ids_train, ids_test, modele, nom, a.sortie)
    else:
        print(f"\nValidation croisée à 5 blocs sur le train ({len(ids_train)} joueurs) :")
        if a.jeux:
            voulus = [j.strip() for j in a.jeux.split(",")]
            inconnus = [j for j in voulus + ([a.reference] if a.reference else []) if j not in jeux]
            if inconnus:
                ap.error(f"jeux inconnus : {inconnus}. Disponibles : {list(jeux)}")
            jeux = {n: X_ for n, X_ in jeux.items() if n in ("baseline", a.reference) or n in voulus}
        validation_croisee(jeux, y, ids_train, [m.strip() for m in a.modeles.split(",")], a.sortie, a.reference)


if __name__ == "__main__":
    main()
