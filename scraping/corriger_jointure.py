"""
Correction de la jointure joueur <-> page Wikipédia.

DÉFAUT CORRIGÉ : le premier filtre demandait « football » et l'année de naissance, sans vérifier le nom.
  - des pages qui ne parlent pas du joueur passaient (« 2000 in association football ») ;
  - les pages qui disent « soccer » (États-Unis, Australie, Canada) étaient rejetées.

On ne reprend que les joueurs suspects (verdict de analyse/verifier_jointure.py autre que « sure »).
NOUVELLE RÈGLE, dans l'ordre :
  1. « football » ou « soccer » + un mot du nom dans le titre + date de naissance COMPLÈTE au début de la page ;
  2. sinon « football » ou « soccer » + TOUS les mots du nom dans le titre + année de naissance
     (utile quand la page ne donne pas la date complète). La page déjà trouvée passe avant les autres ;
  3. sinon : not_found.

Les fichiers d'origine ne sont PAS modifiés. Sorties :
  data/corrections.jsonl          journal des joueurs repris (permet de reprendre après un arrêt)
  data/wiki_T_corrige.jsonl       une seule ligne par joueur : À UTILISER pour la suite
  data/wiki_T_liens_corrige.jsonl liens déjà relevés pour les pages qui n'ont pas changé

    caffeinate -i python scraping/corriger_jointure.py
"""
import collections
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analyse"))
import scraper_wikipedia_T as scraper                                          # noqa: E402
from verifier_jointure import date_trouvee, nom_trouve, simplifier             # noqa: E402

DATA = Path("data")
# Mots du sport acceptés, et signes qu'une page ne parle pas d'une personne (nom de famille, compétition, homonymie)
SPORT = re.compile(r"\b(football|soccer)", re.I)
TITRE_EXCLU = re.compile(r"surname|given name|disambiguation|^\d{4}\b|championship|squads", re.I)
TEXTE_EXCLU = re.compile(r"may refer to|is an? [\w ]*(surname|given name)", re.I)


# Pages rejetées par la règle automatique, mais confirmées à la main (la date diffère entre Transfermarkt et Wikipédia).
# player_id -> mot du club à la date T, qui doit figurer dans la page
CONFIRMEES = {225236: "Kilmarnock", 454121: "Porto", 516722: "Spartak", 341516: "Moreirense"}


def tous_les_mots(nom, titre):
    """Dit si TOUS les mots du nom sont dans le titre. Plus strict que nom_trouve(), qui se contente d'un seul."""
    mots = [m for m in re.findall(r"[^\W\d_]+", simplifier(nom)) if len(m) >= 3]
    return bool(mots) and all(nom_trouve(m, titre) for m in mots)


def niveau(nom, naissance, titre, texte):
    """Donne une note à une page candidate : est-ce bien celle du joueur ?

      2  preuve forte   : un mot du nom dans le titre ET la date de naissance complète ;
      1  preuve moyenne : tous les mots du nom dans le titre ET l'année de naissance ;
      0  refusée.

    C'est ici que se trouve la règle corrigée. L'ancienne demandait seulement « football » et l'année.
    """
    debut = texte[:1500]
    # 1. Éliminer ce qui n'est pas la page d'un footballeur (dont les joueurs de football américain)
    if not SPORT.search(debut) or "american football" in debut[:400].lower() \
            or TITRE_EXCLU.search(titre) or TEXTE_EXCLU.search(debut[:300]):
        return 0
    # 2. Preuve forte
    if date_trouvee(texte, naissance) and nom_trouve(nom, titre):
        return 2
    # 3. Preuve moyenne
    if tous_les_mots(nom, titre) and str(naissance.year) in debut[:700]:
        # Date complète différente : souvent un simple désaccord entre Transfermarkt et Wikipédia. On accepte si le
        # nom a au moins deux mots ; pour un surnom d'un seul mot (« Vitinha »), le risque d'homonyme est trop grand.
        autre = re.search(rf"born[^)]{{0,40}}?(\d{{1,2}}\s+[A-Z][a-z]+|[A-Z][a-z]+\s+\d{{1,2}},?)\s+{naissance.year}", debut)
        return 0 if autre and len(re.findall(r"[^\W\d_]{3,}", nom)) < 2 else 1
    return 0


def chercher(nom, naissance):
    """Cherche la page d'un joueur de trois façons, et renvoie la mieux notée : (note, titre, numéro de page).

    Les trois recherches vont de la plus précise à la plus large. La deuxième utilise « soccer », le mot employé
    aux États-Unis, en Australie et au Canada. On s'arrête dès qu'on a une preuve forte.
    """
    meilleur = (0, None, None)
    for requete in (f"{nom} footballer born {naissance.year}", f"{nom} soccer player", f'intitle:"{nom}"'):
        d = scraper.api({"action": "query", "generator": "search", "gsrlimit": 10, "gsrsearch": requete,
                         "prop": "extracts", "exintro": 1, "explaintext": 1, "exlimit": "max"}, cle="query", essais=2)
        for p in sorted(d.get("query", {}).get("pages", []), key=lambda p: p.get("index", 99)):
            n = niveau(nom, naissance, p["title"], p.get("extract") or "")
            if n > meilleur[0]:
                meilleur = (n, p["title"], p.get("pageid"))
        if meilleur[0] == 2:
            break
    return meilleur


def reprendre(pid, nom, naissance, ancien):
    """Refait le travail pour UN joueur suspect, et décide quoi garder.

    `ancien` est la fiche obtenue lors de la première collecte. Quatre issues possibles, notées dans « correction » :
      gardee       la page trouvée au départ était la bonne ;
      nouvelle     une autre page est meilleure : on la lit à la date T, comme dans le scraper ;
      aucune_page  rien de convaincant : mieux vaut aucune page qu'une mauvaise ;
      (page_after_T si la bonne page a été créée après T)
    """
    base = {"player_id": int(pid), "name": nom, "birth_year": int(naissance.year),
            "scraped_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    n, titre, pageid = chercher(nom, naissance)
    # Sans preuve forte pour une nouvelle page, l'ancienne reste prioritaire si elle est acceptable
    if n < 2 and ancien.get("status") == "ok" and niveau(nom, naissance, ancien["title"], ancien["text"]) == 1:
        return {**ancien, "correction": "gardee"}
    if n == 0:
        return {**base, "status": "not_found", "correction": "aucune_page"}
    if ancien.get("status") == "ok" and titre == ancien["title"]:
        return {**ancien, "correction": "gardee"}
    # Nouvelle page : on réutilise les fonctions du scraper, pour appliquer exactement la même méthode à tous
    revid, ts = scraper.revision_a_T(titre)
    if revid is None:
        return {**base, "status": "page_after_T", "title": titre, "pageid": pageid, "correction": "nouvelle"}
    texte, liens = scraper.page_a_T(revid)
    return {**base, "status": "ok", "title": titre, "pageid": pageid, "revid_T": revid, "rev_timestamp_T": ts,
            "n_words": len(texte.split()), "text": texte, "links": liens, "correction": "nouvelle"}


def lire(chemin):
    """Lit un fichier JSON Lines et renvoie {joueur: sa fiche}."""
    d = {}
    if chemin.exists():
        with open(chemin, encoding="utf-8") as f:
            for ligne in f:
                try:
                    r = json.loads(ligne)
                except json.JSONDecodeError:
                    continue
                d[r["player_id"]] = r                        # la dernière ligne d'un joueur l'emporte
    return d


def ecrire(chemin, lignes):
    """Écrit une liste de fiches dans un fichier JSON Lines (une fiche par ligne)."""
    with open(chemin, "w", encoding="utf-8") as f:
        for r in lignes:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    """Reprend les joueurs suspects, puis assemble les fichiers corrigés.

    1. Liste les suspects d'après controle_automatique.csv.
    2. Cherche une meilleure page pour chacun (journal enregistré au fur et à mesure).
    3. Remplace les anciennes fiches par les nouvelles.
    4. Ajoute les pages confirmées à la main, et vérifie qu'une page n'appartient qu'à un seul joueur.
    5. Écrit les fichiers corrigés et affiche le bilan, avant et après.

    Si on relance ce script, il faut relancer ensuite liens_wikitext_T.py : les liens des nouvelles pages sont à relire.
    """
    joueurs = pd.read_csv(DATA / "donnees_propres.csv", parse_dates=["date_of_birth"]).set_index("player_id")
    origine = lire(DATA / "wiki_T.jsonl")
    verdict = pd.read_csv(DATA / "controle_automatique.csv").set_index("player_id")["verdict"]
    suspects = [p for p in verdict.index if verdict[p] in ("fausse", "a_regarder", "not_found", "error")]
    journal = DATA / "corrections.jsonl"
    faits = {p for p, r in lire(journal).items() if r["status"] != "error"}
    a_faire = [p for p in suspects if p not in faits]
    print(f"{len(suspects)} joueurs suspects, {len(faits)} déjà repris, {len(a_faire)} à traiter")

    # --- Reprise des joueurs suspects, un par un
    t0 = time.time()
    with open(journal, "a", encoding="utf-8") as f:
        for i, p in enumerate(a_faire, 1):
            x = joueurs.loc[p]
            try:
                r = reprendre(p, x["name"], x["date_of_birth"], origine[p])
            except scraper.Bloque as e:
                sys.exit(f"ARRÊT (blocage Wikipédia) : {e}\nRelance dans une heure : la reprise est automatique.")
            except Exception as e:  # noqa: BLE001
                print("erreur", x["name"], e)
                r = {"player_id": int(p), "name": x["name"], "status": "error", "error": str(e)[:300]}
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            if i % 25 == 0 or i == len(a_faire):
                print(f"{i}/{len(a_faire)}  (reste ~{(time.time() - t0) / i * (len(a_faire) - i) / 60:.0f} min)", flush=True)

    # --- Assemblage : les fiches corrigées remplacent les anciennes, toutes les autres sont conservées
    final = {**origine, **lire(journal)}
    # Pages confirmées à la main, gardées seulement si elles citent le club du joueur
    for p, club in CONFIRMEES.items():
        if p in origine and origine[p]["status"] == "ok":
            trouve = club.lower() in origine[p]["text"].lower()
            print(f"confirmation manuelle : {joueurs.loc[p, 'name']} -> {origine[p]['title']} | {club} dans la page : "
                  f"{'oui, page gardée' if trouve else 'NON, page écartée'}")
            if trouve:
                final[p] = {**origine[p], "correction": "confirmee"}
    # une page = un seul joueur : si deux joueurs la partagent, on garde celui dont la date complète correspond
    par_page = collections.defaultdict(list)
    for p, r in final.items():
        if r["status"] == "ok":
            par_page[r["title"]].append(p)
    for titre, ps in par_page.items():
        if len(ps) > 1:
            bons = [p for p in ps if date_trouvee(final[p]["text"], joueurs.loc[p, "date_of_birth"])]
            for p in ps:
                if len(bons) != 1 or p != bons[0]:
                    print(f"page partagée « {titre} » : retirée à {joueurs.loc[p, 'name']}")
                    final[p] = {"player_id": int(p), "name": joueurs.loc[p, "name"], "status": "not_found",
                                "correction": "page_partagee"}
    # --- Écriture : les liens déjà relevés ne sont repris que si la version de la page n'a pas changé
    ecrire(DATA / "wiki_T_corrige.jsonl", [final[p] for p in joueurs.index if p in final])
    ecrire(DATA / "wiki_T_liens_corrige.jsonl",
           [l for p, l in lire(DATA / "wiki_T_liens.jsonl").items()
            if final[p]["status"] == "ok" and final[p]["revid_T"] == l["revid_T"]])

    # --- Bilan, avant et après la correction
    print("\n=== Bilan ===")
    print(pd.DataFrame({"avant": pd.Series([r["status"] for r in origine.values()]).value_counts(),
                        "apres": pd.Series([r["status"] for r in final.values()]).value_counts()}).fillna(0).astype(int).to_string())
    print("\nJoueurs repris :", dict(collections.Counter(final[p].get("correction", final[p]["status"]) for p in suspects)))
    print("\nCouverture par pays (part de joueurs avec une page ok), avant (pages fausses exclues) -> après :")
    for pays in ["United States", "Australia", "Canada", "Ukraine", "Russia", "Belgium"]:
        ids = [p for p in joueurs.index[joueurs["country_of_citizenship"] == pays] if p in final]
        if not ids:
            continue
        av = sum(origine[p]["status"] == "ok" and verdict[p] != "fausse" for p in ids)
        ap = sum(final[p]["status"] == "ok" for p in ids)
        print(f"  {pays:15s} {av / len(ids):4.0%} -> {ap / len(ids):4.0%}   ({len(ids)} joueurs)")


if __name__ == "__main__":
    main()
