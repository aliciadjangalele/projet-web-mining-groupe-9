"""
Construction et analyse du graphe à partir des pages Wikipédia (lues à la date T).

Deux graphes sont construits à partir de data/wiki_T_corrige.jsonl :

  A) Graphe DIRIGÉ « joueur -> joueur » : une arête i -> j si la page de i contient un lien
     vers la page de j. C'est le graphe « naturel » du web (PageRank, HITS ont un sens).
     Il est probablement très clairsemé : on le mesure avant de décider de s'en servir.

  B) Projection NON DIRIGÉE et pondérée « joueur - joueur » : deux joueurs sont reliés s'ils
     partagent au moins `--min-partages` pages liées (club, sélection, entraîneur, ...).
     Le poids est le nombre de pages partagées. C'est exactement la construction du cours
     (acteurs reliés s'ils jouent dans les mêmes films, poids = nombre de films communs).
     Les pages « hubs » (liées par trop de joueurs : « Association football », « UEFA », ...)
     sont retirées : elles relieraient tout le monde avec tout le monde.

AUCUNE variable ici n'utilise la cible. Les liens datent d'avant T (lecture de la révision à T).
La seule variable qui utilise une valeur marchande est la moyenne de `log_valeur_avant_T`
des voisins : elle est connue à T, donc sans fuite.

Sorties (dossier --sortie-dir, par défaut data/graphe) :
  - graphe_features.csv       une ligne par joueur ayant une page, à joindre sur player_id
  - diagnostic_seuils.csv     densité / composantes selon le seuil `min-partages`
  - hubs_retires.csv          les pages retirées car trop fréquentes
  - projection.gexf           à ouvrir dans Gephi (projection pondérée, attributs des joueurs)
  - noeuds.csv, aretes.csv    mêmes données au format tableau (comme actors.txt / links.txt du cours)

Exemple :
    python link_analysis/graphe_liens.py data/wiki_T_corrige.jsonl --table data/donnees_propres.csv \
        --liens data/wiki_T_liens_corrige.jsonl --redirections data/redirections.csv

Les joueurs sans page Wikipédia n'ont pas de ligne : dans le modèle, jointure à gauche + indicatrice
« a_une_page » (sinon on perd ces joueurs, ou on confond « pas de page » et « page sans voisins »).
"""
import argparse
import json
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components, shortest_path


# ----------------------------------------------------------------------------------------
# 1. Lecture des pages
# ----------------------------------------------------------------------------------------
def lire_pages(chemin, chemin_liens=None, chemin_redirections=None):
    """Renvoie un DataFrame (player_id, title, links) pour les pages au statut 'ok'.

    chemin_liens : data/wiki_T_liens.jsonl (liens extraits du wikitexte à T, SANS fuite). Sans lui, on
    utilise le champ `links` du scraper, qui contient des liens de boîtes de navigation ACTUELLES (fuite).
    chemin_redirections : data/redirections.csv (de, vers), pour fusionner les titres qui redirigent."""
    lignes, statuts = [], {}
    with open(chemin, encoding="utf-8") as f:
        for ligne in f:
            ligne = ligne.strip()
            if not ligne:
                continue
            r = json.loads(ligne)
            statuts[r["status"]] = statuts.get(r["status"], 0) + 1
            if r["status"] == "ok":
                lignes.append({"player_id": r["player_id"], "title": r["title"], "links": r["links"]})
    print("Statuts dans le fichier :", statuts)
    pages = pd.DataFrame(lignes).drop_duplicates("player_id", keep="last").reset_index(drop=True)

    if chemin_liens:
        liens_T = {}
        with open(chemin_liens, encoding="utf-8") as f:
            for ligne in f:
                if ligne.strip():
                    r = json.loads(ligne)
                    liens_T[r["player_id"]] = r["links"]
        absents = ~pages["player_id"].isin(liens_T)
        if absents.any():
            print(f"{absents.sum()} pages sans liens du wikitexte (révision introuvable) : ignorées.")
        pages = pages[~absents].copy()
        pages["links"] = pages["player_id"].map(liens_T)
        print("Liens : wikitexte de la révision à T (sans boîtes de navigation actuelles).")
    else:
        print("!" * 90)
        print("ATTENTION : liens du champ `links` du scraper. Ils incluent les boîtes de navigation dans leur")
        print("version ACTUELLE (postérieure à T) : FUITE. À n'utiliser que pour tester ; lancer liens_wikitext_T.py.")
        print("!" * 90)

    if chemin_redirections:
        red = pd.read_csv(chemin_redirections).dropna()
        vers = dict(zip(red["de"], red["vers"]))
        pages["links"] = pages["links"].apply(lambda ls: sorted({vers.get(t, t) for t in ls}))
        print(f"Redirections appliquées : {sum(a != b for a, b in vers.items())} titres remplacés par leur cible.")
    # deux joueurs ne peuvent pas partager la même page : on garde le premier (cas d'homonymes mal appariés)
    doublons = pages["title"].duplicated(keep="first")
    if doublons.any():
        print(f"ATTENTION : {doublons.sum()} joueurs pointent vers une page déjà utilisée, ignorés.")
        pages = pages[~doublons].reset_index(drop=True)
    return pages


# ----------------------------------------------------------------------------------------
# 2. Graphe A : liens directs joueur -> joueur (dirigé)
# ----------------------------------------------------------------------------------------
def graphe_dirige(pages):
    """Graphe A : une flèche i -> j si la page du joueur i contient un lien vers la page du joueur j."""
    # Pour savoir si une page liée est celle d'un de nos joueurs : titre de page -> player_id.
    titre_vers_id = dict(zip(pages["title"], pages["player_id"]))
    G = nx.DiGraph()
    G.add_nodes_from(pages["player_id"])
    for pid, liens in zip(pages["player_id"], pages["links"]):
        for titre in liens:
            cible = titre_vers_id.get(titre)
            if cible is not None and cible != pid:
                G.add_edge(pid, cible)
    return G


def stats_graphe(nom, G):
    """Affiche la taille du graphe, sa densité (part des liens possibles qui existent) et ses nœuds isolés."""
    n, m = G.number_of_nodes(), G.number_of_edges()
    # Nombre de liens possibles : n(n-1) si le lien a un sens, moitié moins s'il n'en a pas.
    dens = m / (n * (n - 1)) if G.is_directed() else 2 * m / (n * (n - 1))
    isoles = sum(1 for _, d in G.degree() if d == 0)
    print(f"\n[{nom}] {n} nœuds, {m} arêtes, densité {dens:.5f}, "
          f"{isoles} nœuds isolés ({100 * isoles / n:.1f} %)")


def variables_dirigees(G):
    """Degrés, PageRank, HITS du graphe dirigé."""
    out = pd.DataFrame(index=list(G.nodes()))
    out["dir_deg_entrant"] = pd.Series(dict(G.in_degree()))
    out["dir_deg_sortant"] = pd.Series(dict(G.out_degree()))
    # PageRank : nœuds sans lien sortant traités comme sautant uniformément (convention de networkx)
    out["dir_pagerank"] = pd.Series(nx.pagerank(G, alpha=0.85, max_iter=500, tol=1e-10))
    try:
        hubs, autorites = nx.hits(G, max_iter=1000, tol=1e-10)
        out["dir_hub"], out["dir_autorite"] = pd.Series(hubs), pd.Series(autorites)
    except nx.PowerIterationFailedConvergence:
        print("HITS n'a pas convergé : variables dir_hub / dir_autorite omises.")
    return out


# ----------------------------------------------------------------------------------------
# 3. Graphe B : projection joueur - joueur via les pages partagées
# ----------------------------------------------------------------------------------------
def matrice_joueurs_pages(pages, part_max_hub):
    """Matrice creuse joueurs x pages liées (0/1), sans les pages hubs ni les pages liées une seule fois."""
    n = len(pages)
    # Une ligne par joueur, une colonne par page liée, 1 si le joueur a ce lien. La matrice est « creuse » :
    # on n'écrit que les 1, car presque toutes les cases valent 0.
    index_pages, lignes, colonnes = {}, [], []
    for i, liens in enumerate(pages["links"]):
        for titre in set(liens):
            j = index_pages.setdefault(titre, len(index_pages))
            lignes.append(i)
            colonnes.append(j)
    B = sp.csr_matrix((np.ones(len(lignes), dtype=np.int32), (lignes, colonnes)),
                      shape=(n, len(index_pages)))
    noms = np.array(list(index_pages.keys()))
    df = np.asarray(B.sum(axis=0)).ravel()                      # nombre de joueurs qui lient chaque page
    hub = df > part_max_hub * n
    rare = df < 2                                               # une page liée par un seul joueur ne relie personne
    hubs_retires = pd.DataFrame({"page": noms[hub], "nb_joueurs": df[hub]}).sort_values("nb_joueurs", ascending=False)
    garde = ~hub & ~rare
    print(f"\nPages liées distinctes : {len(noms)} | hubs retirés (> {part_max_hub:.0%} des joueurs) : {hub.sum()} | "
          f"pages liées 1 seule fois : {rare.sum()} | pages gardées : {garde.sum()}")
    return B[:, np.where(garde)[0]].tocsr(), hubs_retires


def co_liens(B):
    """Matrice triangulaire supérieure des pages partagées par chaque paire de joueurs."""
    # B x B transposée : la case (i, j) compte les pages que les joueurs i et j ont en commun.
    # On retire la diagonale (un joueur avec lui-même) et on garde chaque paire une seule fois.
    C = (B @ B.T).tocsr()
    C.setdiag(0)
    C.eliminate_zeros()
    return sp.triu(C, k=1).tocoo()


def diagnostic_seuils(C, n, seuils):
    """Densité, isolés et plus grande composante selon le seuil de pages partagées."""
    lignes = []
    for s in seuils:
        masque = C.data >= s
        m = int(masque.sum())
        A = sp.coo_matrix((np.ones(m), (C.row[masque], C.col[masque])), shape=(n, n))
        nb_comp, etiquettes = connected_components(A, directed=False)
        taille_max = np.bincount(etiquettes).max()
        degres = np.bincount(np.concatenate([C.row[masque], C.col[masque]]), minlength=n)
        lignes.append({"min_partages": s, "aretes": m, "densite": 2 * m / (n * (n - 1)),
                       "degre_moyen": 2 * m / n, "isoles_%": 100 * (degres == 0).mean(),
                       "composantes": nb_comp, "taille_plus_grande_composante": int(taille_max)})
    return pd.DataFrame(lignes)


def construire_projection(C, ids, min_partages):
    """Graphe B : relie deux joueurs qui partagent au moins `min_partages` pages. Poids = nombre de pages partagées."""
    # On ne garde que les paires qui partagent assez de pages.
    masque = C.data >= min_partages
    G = nx.Graph()
    G.add_nodes_from(ids)
    G.add_weighted_edges_from(zip(ids[C.row[masque]], ids[C.col[masque]], C.data[masque].astype(int)))
    return G


def harmonique_approchee(G, ids, k, graine):
    """Fermeture harmonique approchée par k pivots tirés au hasard (BFS depuis chaque pivot).

    Exacte = BFS depuis TOUS les nœuds. On estime à partir de k nœuds pour gagner du temps :
    h(v) ~ n/k * somme_pivots 1/d(pivot, v)   (estimateur sans biais) ; les nœuds inaccessibles comptent 0
    (adapté aux graphes non connexes, contrairement à la fermeture classique)."""
    n = len(ids)
    A = nx.to_scipy_sparse_array(G, nodelist=list(ids), weight=None, format="csr")
    k = min(k, n)
    pivots = np.random.default_rng(graine).choice(n, size=k, replace=False)
    # D[p, v] = nombre d'étapes du pivot p au joueur v. On prend ensuite 1 / distance :
    # un joueur proche compte beaucoup, un joueur inaccessible compte 0.
    D = shortest_path(A, method="D", directed=False, unweighted=True, indices=pivots)
    with np.errstate(divide="ignore"):
        inv = np.where((D > 0) & np.isfinite(D), 1.0 / D, 0.0)
    return pd.Series(n / k * inv.sum(axis=0), index=ids)


def variables_projection(G, ids, table, k_betweenness, graine):
    """Calcule la position de chaque joueur dans le graphe B (une ligne par joueur).

    proj_degre                   nombre de voisins
    proj_force                   somme des poids des liens
    proj_pagerank                importance : être relié à des joueurs eux-mêmes bien reliés
    proj_intermediarite          servir de pont entre des groupes
    proj_fermeture_harmonique    être proche de tous les autres
    proj_taille_composante       taille du morceau de graphe où se trouve le joueur
    proj_communaute              groupe trouvé par Louvain (pour Gephi seulement)
    proj_voisins_log_valeur_T    valeur moyenne des voisins, connue à T"""
    out = pd.DataFrame(index=list(ids))
    out["proj_degre"] = pd.Series(dict(G.degree()))
    out["proj_force"] = pd.Series(dict(G.degree(weight="weight")))           # somme des poids
    out["proj_pagerank"] = pd.Series(nx.pagerank(G, alpha=0.85, weight="weight", max_iter=500, tol=1e-10))
    print(f"Intermédiarité approchée sur {min(k_betweenness, len(ids))} pivots (graine {graine}) ...")
    # On part de 300 joueurs tirés au sort au lieu de tous : estimation, pour gagner plusieurs minutes de calcul.
    out["proj_intermediarite"] = pd.Series(nx.betweenness_centrality(G, k=min(k_betweenness, len(ids)), seed=graine))
    print("Fermeture harmonique approchée ...")
    out["proj_fermeture_harmonique"] = harmonique_approchee(G, np.array(list(ids)), k_betweenness, graine)

    # Composante : ensemble de joueurs reliés entre eux, directement ou de proche en proche.
    comp = {}
    for c in nx.connected_components(G):
        for v in c:
            comp[v] = len(c)
    out["proj_taille_composante"] = pd.Series(comp)

    # Louvain : cherche des groupes de joueurs plus reliés entre eux qu'avec le reste du graphe.
    communautes = nx.community.louvain_communities(G, weight="weight", seed=graine)
    out["proj_communaute"] = pd.Series({v: i for i, c in enumerate(communautes) for v in c})
    print(f"Louvain : {len(communautes)} communautés.")

    # Moyenne (pondérée) du log de la valeur à T des voisins : connue à T, donc sans fuite.
    if table is not None and "log_valeur_avant_T" in table.columns:
        val = table.set_index("player_id")["log_valeur_avant_T"].to_dict()
        moy = {}
        for v in G.nodes():
            # Moyenne pondérée : un voisin avec qui on partage beaucoup de pages compte davantage.
            num = den = 0.0
            for u, d in G[v].items():
                if u in val and not pd.isna(val[u]):
                    num += d["weight"] * val[u]
                    den += d["weight"]
            moy[v] = num / den if den > 0 else np.nan
        out["proj_voisins_log_valeur_T"] = pd.Series(moy)
    return out


# ----------------------------------------------------------------------------------------
# 4. Export pour Gephi
# ----------------------------------------------------------------------------------------
def exporter_gephi(G, variables, table, pages, dossier):
    """Écrit le graphe et les informations des joueurs dans des fichiers lisibles par Gephi."""
    attributs = pages[["player_id", "title"]].rename(columns={"title": "page_wikipedia"}).set_index("player_id")
    if table is not None:
        colonnes = [c for c in ["name", "championnat_T", "club_T", "position", "log_valeur_avant_T",
                                "log_valeur_cible"] if c in table.columns]
        attributs = attributs.join(table.set_index("player_id")[colonnes])
    # log_valeur_cible n'est là que pour COLORIER le graphe dans Gephi : jamais comme variable d'un modèle.
    noeuds = attributs.join(variables, how="left")

    H = G.copy()
    for pid, ligne in noeuds.iterrows():
        if pid in H:
            # on n'écrit pas les valeurs manquantes (GEXF refuse de mélanger texte et nombres dans une colonne)
            # et on convertit les types numpy en types Python
            H.nodes[pid].update({k: (v.item() if hasattr(v, "item") else v)
                                 for k, v in ligne.items() if not pd.isna(v)})
            H.nodes[pid]["Label"] = str(ligne.get("name", pid))
    nx.write_gexf(H, dossier / "projection.gexf")
    noeuds.reset_index().to_csv(dossier / "noeuds.csv", index=False)
    pd.DataFrame([(u, v, d["weight"]) for u, v, d in G.edges(data=True)],
                 columns=["source", "cible", "poids"]).to_csv(dossier / "aretes.csv", index=False)


# ----------------------------------------------------------------------------------------
def main():
    """Enchaîne : lecture, graphe A, graphe B, calcul des variables, écriture des fichiers."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jsonl", help="data/wiki_T.jsonl")
    ap.add_argument("--table", default=None, help="data/donnees_propres.csv (attributs et valeur à T)")
    ap.add_argument("--liens", default=None, help="data/wiki_T_liens.jsonl (sortie de liens_wikitext_T.py) : À UTILISER")
    ap.add_argument("--redirections", default=None, help="data/redirections.csv (optionnel)")
    ap.add_argument("--sortie-dir", default="data/graphe")
    ap.add_argument("--min-partages", type=int, default=5, help="seuil de pages partagées pour relier deux joueurs")
    ap.add_argument("--part-max-hub", type=float, default=0.05, help="une page liée par plus de cette part de joueurs est un hub")
    ap.add_argument("--k-pivots", type=int, default=300, help="pivots pour l'intermédiarité et la fermeture approchées")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    dossier = Path(a.sortie_dir)
    dossier.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(a.table) if a.table else None
    pages = lire_pages(a.jsonl, a.liens, a.redirections)
    n = len(pages)
    print(f"{n} joueurs avec une page Wikipédia valide.")

    # --- Graphe A : dirigé
    GA = graphe_dirige(pages)
    stats_graphe("A. dirigé joueur->joueur", GA)
    varA = variables_dirigees(GA)

    # --- Graphe B : projection
    B, hubs = matrice_joueurs_pages(pages, a.part_max_hub)
    hubs.to_csv(dossier / "hubs_retires.csv", index=False)
    print("Hubs retirés (les plus fréquents) :", ", ".join(hubs["page"].head(8)) or "aucun")
    C = co_liens(B)
    ids = pages["player_id"].to_numpy()
    # Ce tableau sert à choisir le seuil : trop bas, tout le monde est relié ; trop haut, le graphe se casse.
    diag = diagnostic_seuils(C, n, [1, 2, 3, 5, 8, 10, 15, 20])
    diag.to_csv(dossier / "diagnostic_seuils.csv", index=False)
    print("\nDiagnostic de la projection selon le seuil de pages partagées :")
    print(diag.round(4).to_string(index=False))

    GB = construire_projection(C, ids, a.min_partages)
    stats_graphe(f"B. projection (>= {a.min_partages} pages partagées)", GB)
    varB = variables_projection(GB, ids, table, a.k_pivots, a.seed)

    # --- Fusion et sorties
    feats = pd.DataFrame({"player_id": ids}).set_index("player_id")
    feats["n_pages_liees"] = pages.set_index("player_id")["links"].apply(len)
    # proj_communaute : numéro arbitraire (Louvain) -> gardé pour Gephi / noeuds.csv, pas comme variable numérique
    feats = feats.join(varA).join(varB.drop(columns="proj_communaute")).reset_index()
    feats.to_csv(dossier / "graphe_features.csv", index=False)
    exporter_gephi(GB, varB, table, pages, dossier)
    print(f"\nÉcrit dans {dossier}/ : graphe_features.csv ({feats.shape[0]} lignes, {feats.shape[1]} colonnes), "
          "diagnostic_seuils.csv, hubs_retires.csv, projection.gexf, noeuds.csv, aretes.csv")

    # --- Contrôle d'homophilie (diagnostic, pas une variable) : la valeur d'un joueur ressemble-t-elle à celle de ses voisins ?
    if table is not None and "proj_voisins_log_valeur_T" in feats:
        d = feats.merge(table[["player_id", "log_valeur_avant_T"]], on="player_id").dropna(
            subset=["proj_voisins_log_valeur_T", "log_valeur_avant_T"])
        if len(d) > 10:
            print(f"Corrélation entre log_valeur_avant_T et la moyenne de ses voisins : "
                  f"{d['log_valeur_avant_T'].corr(d['proj_voisins_log_valeur_T']):.3f} (sur {len(d)} joueurs)")


if __name__ == "__main__":
    main()
