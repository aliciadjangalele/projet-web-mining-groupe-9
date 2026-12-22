"""Collecte Wikipédia (texte + liens) de chaque joueur, tel que la page était à la date T.

Pourquoi la version à T ? La cible est la valeur de mai-juin 2026 ; une page lue aujourd'hui
contient des événements postérieurs à T (transferts, blessures, saison 2025-26) = fuite
d'information. On lit donc la dernière révision antérieure à T = 2025-06-01.

Pour chaque joueur, 3 requêtes :
  1. recherche + validation (extrait d'introduction : "football" et année de naissance)
  2. dernière révision de la page avant T
  3. texte et liens de cette révision (action=parse&oldid=...)

Ce script est la PREMIÈRE étape de la collecte. Deux défauts découverts ensuite sont corrigés ailleurs :
  - des pages attribuées au mauvais joueur     -> corriger_jointure.py
  - des liens actuels dans les anciennes pages -> liens_wikitext_T.py

Sortie : un fichier JSON Lines (une ligne par joueur), écrit au fil de l'eau.
Le script est reprenable : relancé, il saute les joueurs déjà traités.

Usage (depuis la racine du projet) :
    python scraping/scraper_wikipedia_T.py data/donnees_propres.csv --echantillon 10   # test
    caffeinate -i python scraping/scraper_wikipedia_T.py data/donnees_propres.csv      # complet
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

CONTACT = os.environ.get("CONTACT_WIKI", "adresse-a-completer")
HEADERS = {"User-Agent": f"WebMiningUCLouvain/1.0 ({CONTACT})"}
API = "https://en.wikipedia.org/w/api.php"
T_ISO = "2025-06-01T00:00:00Z"   # date de coupure T
PAUSE = 0.6                       # secondes entre deux requêtes (une seule requête à la fois)
MAX_403_DE_SUITE = 3              # on s'arrête plutôt que d'insister
MAX_ERREURS_DE_SUITE = 10

session = requests.Session()
session.headers.update(HEADERS)
_nb_403 = 0


class Bloque(Exception):
    """Signale que Wikipédia refuse nos requêtes.

    C'est une erreur « maison » : elle permet à main() de distinguer un vrai blocage (on arrête tout)
    d'un problème sur un seul joueur (on le note et on passe au suivant).
    """


def api(params, cle=None, essais=5):
    """Envoie UNE question à l'API de Wikipédia et renvoie sa réponse (un dictionnaire Python).

    Toutes les autres fonctions passent par celle-ci : les règles de politesse sont donc écrites une seule fois.
      - une pause avant chaque requête, et maxlag=5 : Wikipédia peut refuser si ses serveurs sont chargés ;
      - 403 (accès refusé)          : on attend 30 s, et on abandonne après 3 refus de suite ;
      - 429 ou 503 (trop de trafic) : on attend le temps demandé par le serveur, puis on réessaie ;
      - réponse vide ou incomplète  : on réessaie un peu plus tard.

    params : la question posée ; cle : le mot attendu dans la réponse ; essais : nombre maximal de tentatives.
    """
    global _nb_403
    params = {**params, "format": "json", "formatversion": 2, "maxlag": 5}
    for essai in range(essais):
        time.sleep(PAUSE)
        r = session.get(API, params=params, timeout=30)
        if r.status_code == 403:
            _nb_403 += 1
            if _nb_403 >= MAX_403_DE_SUITE:
                raise Bloque(f"{_nb_403} refus 403 de suite : {r.text[:200]}")
            time.sleep(30)
            continue
        if r.status_code in (429, 503):
            try:
                attente = int(r.headers.get("Retry-After", ""))
            except ValueError:
                attente = 10 * (essai + 1)
            time.sleep(min(attente, 120))
            continue
        r.raise_for_status()
        data = r.json()
        if "error" in data:
            if data["error"].get("code") == "maxlag":
                time.sleep(5 * (essai + 1))
                continue
            raise RuntimeError(f"API {data['error'].get('code')}: {data['error'].get('info')}")
        _nb_403 = 0
        if cle and cle not in data and essai < essais - 1:
            time.sleep(2 * (essai + 1))   # réponse vide passagère
            continue
        return data
    raise RuntimeError("trop de tentatives")


def trouver_page(nom, annee):
    """Trouve la page Wikipédia d'un joueur à partir de son nom et de son année de naissance.

    1. On cherche « nom footballer born année » et on garde les 5 premiers résultats.
    2. On les lit du plus au moins pertinent, et on accepte le premier dont le début contient
       « football » ET l'année de naissance. Cela écarte la plupart des homonymes.

    On lit ici l'introduction actuelle : elle sert seulement à identifier le joueur, pas à décrire sa carrière.
    Renvoie (titre, numéro de page), ou (None, None) si aucune page ne convient.

    LIMITE : le nom n'est pas vérifié et le mot « soccer » n'est pas accepté. Corrigé dans corriger_jointure.py.
    """
    d = api({"action": "query", "generator": "search", "gsrlimit": 5,
             "gsrsearch": f"{nom} footballer born {annee}",
             "prop": "extracts", "exintro": 1, "explaintext": 1, "exlimit": "max"},
            cle="query", essais=2)
    pages = d.get("query", {}).get("pages", [])
    for p in sorted(pages, key=lambda p: p.get("index", 99)):
        intro = (p.get("extract") or "")[:700].lower()
        if "football" in intro and str(annee) in intro:
            return p["title"], p.get("pageid")
    return None, None


def revision_a_T(titre):
    """Trouve la version de la page qui était en ligne à la date T (1er juin 2025).

    Wikipédia garde toutes les anciennes versions. On part de T (rvstart), on remonte vers le passé
    (rvdir="older") et on demande une seule version (rvlimit=1) : c'est la dernière écrite avant T.
    C'est cette étape qui évite de lire des informations de la période à prédire.

    Renvoie (numéro de la version, sa date), ou (None, None) si la page a été créée après T.
    """
    d = api({"action": "query", "prop": "revisions", "titles": titre, "rvlimit": 1,
             "rvdir": "older", "rvstart": T_ISO, "rvprop": "ids|timestamp"}, cle="query")
    pages = d.get("query", {}).get("pages", [])
    revs = pages[0].get("revisions") if pages else None
    if not revs:
        return None, None
    return revs[0]["revid"], revs[0]["timestamp"]


def html_vers_texte(html):
    """Transforme le code HTML d'une page en texte simple.

    1. On supprime ce qui n'est pas du texte rédigé : tableaux, références, encadrés, images, menus.
    2. On garde uniquement les paragraphes (balises <p>), un par ligne.

    Supprimer les encadrés est important : Wikipédia les affiche dans leur version ACTUELLE,
    même sur une ancienne page. Les garder ferait entrer des informations postérieures à T.
    """
    soup = BeautifulSoup(html, "html.parser")
    for sel in ["table", "style", "sup.reference", "div.navbox", "div.reflist", "div.hatnote",
                "ol.references", "span.mw-editsection", "div.thumb", "figure", ".mw-empty-elt"]:
        for balise in soup.select(sel):
            balise.decompose()
    racine = soup.select_one("div.mw-parser-output") or soup
    paragraphes = [p.get_text(" ", strip=True) for p in racine.find_all("p")]
    return "\n".join(p for p in paragraphes if p)


def page_a_T(revid):
    """Télécharge le contenu d'une version précise de la page : son texte et ses liens.

    revid est le numéro de version trouvé par revision_a_T().
    Pour les liens, on garde seulement ceux qui mènent à un article existant (ns == 0), sans doublon.

    ATTENTION : ces liens ne servent PAS au graphe. Ils contiennent ceux des encadrés actuels, donc une fuite.
    Le graphe utilise les liens relevés par liens_wikitext_T.py.
    """
    d = api({"action": "parse", "oldid": revid, "prop": "text|links",
             "disableeditsection": 1, "disabletoc": 1}, cle="parse")
    p = d["parse"]
    texte = html_vers_texte(p["text"])
    vus, liens = set(), []
    for lien in p.get("links", []):
        if lien.get("ns") == 0 and lien.get("exists", True) and lien["title"] not in vus:
            vus.add(lien["title"])
            liens.append(lien["title"])
    return texte, liens


def traiter(player_id, nom, annee):
    """Fait tout le travail pour UN joueur, en enchaînant les fonctions précédentes.

    Trouver la page -> trouver sa version à la date T -> lire son texte et ses liens.
    Renvoie une fiche (dictionnaire) avec un statut :
      ok            la page a été trouvée et lue ;
      not_found     aucune page ne correspond au joueur ;
      page_after_T  la page existe, mais elle a été créée après T : on ne l'utilise pas.
    """
    base = {"player_id": int(player_id), "name": nom, "birth_year": int(annee),
            "scraped_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    titre, pageid = trouver_page(nom, annee)
    if titre is None:
        return {**base, "status": "not_found"}
    revid, ts = revision_a_T(titre)
    if revid is None:
        return {**base, "status": "page_after_T", "title": titre, "pageid": pageid}
    texte, liens = page_a_T(revid)
    return {**base, "status": "ok", "title": titre, "pageid": pageid, "revid_T": revid,
            "rev_timestamp_T": ts, "n_words": len(texte.split()), "text": texte, "links": liens}


def deja_traites(sortie):
    """Liste les joueurs déjà présents dans le fichier de sortie, pour ne pas les refaire.

    C'est ce qui permet d'arrêter le script et de le relancer plus tard sans rien perdre.
    Les joueurs au statut « error » ne comptent pas comme faits : ils seront retentés.
    """
    faits = set()
    if sortie.exists():
        with open(sortie, encoding="utf-8") as f:
            for ligne in f:
                try:
                    rec = json.loads(ligne)
                except json.JSONDecodeError:
                    continue            # dernière ligne coupée par une interruption
                if rec.get("status") != "error":   # les erreurs seront retentées
                    faits.add(rec["player_id"])
    return faits


def main():
    """Lance la collecte complète : lit la liste des joueurs et les traite un par un.

    1. Lit le fichier CSV des joueurs (ou un échantillon, pour tester).
    2. Retire ceux qui sont déjà faits.
    3. Traite les autres, et écrit chaque fiche tout de suite : en cas de coupure, on perd au plus un joueur.
    4. S'arrête si Wikipédia nous bloque, ou après 10 erreurs de suite.
    5. Affiche à la fin le nombre de lignes par statut (un joueur retenté peut en avoir plusieurs).
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--sortie", default="data/wiki_T.jsonl")
    ap.add_argument("--echantillon", type=int, help="tester sur N joueurs tirés au hasard")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = pd.read_csv(args.csv, parse_dates=["date_of_birth"])
    if args.echantillon:
        df = df.sample(n=args.echantillon, random_state=args.seed)
    sortie = Path(args.sortie)
    sortie.parent.mkdir(parents=True, exist_ok=True)
    faits = deja_traites(sortie)
    a_faire = df[~df["player_id"].isin(faits)]
    print(f"{len(df)} joueurs demandés, {len(faits)} déjà faits, {len(a_faire)} à traiter")

    debut, erreurs_de_suite = time.time(), 0
    with open(sortie, "a", encoding="utf-8") as f:
        for i, ligne in enumerate(a_faire.itertuples(), 1):
            try:
                rec = traiter(ligne.player_id, ligne.name, ligne.date_of_birth.year)
                erreurs_de_suite = 0
            except Bloque as e:
                print(f"\nARRÊT (blocage Wikipédia) : {e}\nRelance plus tard : la reprise est automatique.")
                sys.exit(1)
            except Exception as e:  # noqa: BLE001 - on note l'erreur et on continue
                erreurs_de_suite += 1
                rec = {"player_id": int(ligne.player_id), "name": ligne.name,
                       "status": "error", "error": str(e)[:300]}
                print("erreur", ligne.name, e)
                if erreurs_de_suite >= MAX_ERREURS_DE_SUITE:
                    print("Trop d'erreurs de suite : arrêt.")
                    sys.exit(1)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if i % 25 == 0 or i == len(a_faire):
                ecoule = time.time() - debut
                reste = ecoule / i * (len(a_faire) - i)
                print(f"{i}/{len(a_faire)}  (reste ~{reste / 60:.0f} min)")

    statuts = pd.read_json(sortie, lines=True)["status"].value_counts()
    print("\n=== Bilan du fichier ===")
    print(statuts)


if __name__ == "__main__":
    main()
