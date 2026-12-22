"""
Liens Wikipédia « tels qu'à T », extraits du WIKITEXTE de la révision à T.

POURQUOI : le champ `links` de data/wiki_T.jsonl vient de action=parse sur l'ancienne révision.
Or MediaWiki affiche une ancienne révision avec la version ACTUELLE des modèles (templates).
Les boîtes de navigation (« effectif actuel du club », « sélection à l'Euro 2028 », ...) ajoutent
donc des liens postérieurs à T, y compris de la période à prédire : c'est une fuite d'information.
Le wikitexte de la révision, lui, ne contient que ce que la page disait réellement à T.

Étape 1 (toujours) : télécharge le wikitexte des révisions `revid_T` par lots de 50 (≈ 105 requêtes
pour 5 000 pages) et écrit data/wiki_T_liens.jsonl (player_id, revid_T, links). Reprise automatique.

Étape 2 (option --resoudre-redirections) : beaucoup de liens pointent vers une redirection
(« Manchester United » -> « Manchester United F.C. »). Le script demande la cible de chaque titre
lié par au moins --min-occurrences joueurs et écrit data/redirections.csv (de, vers).
Limite : les redirections sont celles d'aujourd'hui (renommage de page après T : rare, à mentionner).

À lancer APRÈS la fin de la collecte principale (une seule série de requêtes à la fois vers Wikipédia).

    python scraping/liens_wikitext_T.py data/wiki_T.jsonl --contact prenom.nom@student.uclouvain.be --resoudre-redirections
"""
import argparse
import csv
import html
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import requests

# ---------- Réglages ----------
API = "https://en.wikipedia.org/w/api.php"
PAUSE = 0.6                                # secondes entre deux requêtes, par politesse envers Wikipédia
LOT = 50                                   # maximum autorisé par l'API pour le contenu de plusieurs révisions

# ---------- Motifs pour repérer les liens dans le wikitexte ----------
# Un lien s'écrit [[Page]] ou [[Page|texte affiché]]. On retire d'abord ce que le lecteur ne voit pas comme un
# lien : les commentaires cachés <!-- ... --> et les passages <nowiki>.
COMMENTAIRE = re.compile(r"<!--.*?-->", re.S)
NOWIKI = re.compile(r"<nowiki>.*?</nowiki>", re.S | re.I)
LIEN = re.compile(r"\[\[([^\[\]\|\n]+)")   # cible d'un lien [[Cible]] ou [[Cible|texte affiché]]
# Début des liens qui ne mènent PAS à un article : images, catégories, modèles, autres sites de Wikimedia...
ESPACES_EXCLUS = {"file", "image", "media", "category", "template", "wikipedia", "wp", "help", "portal",
                  "special", "user", "talk", "draft", "module", "mediawiki", "book", "timedtext",
                  "wikt", "wiktionary", "commons", "c", "s", "q", "n", "v", "b", "d", "m", "w", "mw",
                  "meta", "wikisource", "wikiquote", "wikinews", "wikidata", "species", "foundation"}
LANGUE = re.compile(r"[a-z]{2,3}(-[a-z]{2,})*")   # liens interlangues : [[fr:...]], [[zh-yue:...]]


def normaliser(cible):
    """Écrit un titre de page toujours de la même façon, pour qu'une même page ne soit pas comptée deux fois.

    Règles de Wikipédia : « _ » vaut une espace, la partie après « # » désigne une section,
    et la première lettre est toujours une majuscule.
      « arsenal_F.C.#History » -> « Arsenal F.C. »
    Renvoie None si le lien ne mène pas à un article (image, catégorie, autre langue...).
    """
    t = html.unescape(cible).replace("_", " ").replace("\u00a0", " ")
    t = re.sub(r"\s+", " ", t.split("#", 1)[0]).strip()
    t = t.lstrip(":").strip()
    if not t:
        return None                                   # [[#Section]] : lien interne à la page
    # « File:Photo.jpg » est à écarter, mais « Star Wars: Episode I » est un vrai titre : on regarde ce qui précède « : »
    if ":" in t:
        prefixe = t.split(":", 1)[0].strip().lower()
        if prefixe in ESPACES_EXCLUS or prefixe.endswith(" talk") or LANGUE.fullmatch(prefixe):
            return None
    return t[0].upper() + t[1:]


def liens_du_wikitexte(wikitexte):
    """Extrait la liste des pages liées dans le code source d'une page, sans doublon.

    C'est le coeur de la correction : dans ce code source, un encadré comme « effectif du club » n'est qu'un NOM
    de modèle. Son contenu actuel n'y figure pas, donc aucun lien postérieur à T ne peut entrer.
    """
    propre = NOWIKI.sub("", COMMENTAIRE.sub("", wikitexte))
    vus = []
    for m in LIEN.finditer(propre):
        t = normaliser(m.group(1))
        if t and t not in vus:
            vus.append(t)
    return vus


# ----------------------------------------------------------------------------------------
def fabriquer_api(contact):
    """Prépare la fonction api() qui pose les questions à Wikipédia, en nous identifiant avec `contact`.

    Une fonction qui en fabrique une autre : api() garde ainsi en mémoire la connexion et le nombre de refus.
    """
    session = requests.Session()
    session.headers["User-Agent"] = f"WebMiningUCLouvain/1.0 ({contact})"
    refus = {"n": 0}

    def api(params, essais=6):
        """Envoie une question et renvoie la réponse. En cas de problème passager, attend et réessaie."""
        params = {**params, "format": "json", "formatversion": 2, "maxlag": 5}
        for essai in range(essais):
            try:
                r = session.get(API, params=params, timeout=60)
            except requests.RequestException as e:            # coupure du wifi, serveur muet...
                print("  réseau :", e)
                time.sleep(10 * (essai + 1))
                continue
            if r.status_code == 403:                          # accès refusé : on n'insiste pas
                refus["n"] += 1
                if refus["n"] >= 3:
                    sys.exit("ARRÊT : 3 refus 403 de suite. Attendre ~1 h puis relancer (reprise automatique).")
                time.sleep(60)
                continue
            if r.status_code in (429, 503):                   # trop de trafic : on attend le temps demandé
                time.sleep(int(r.headers.get("Retry-After", 10 * (essai + 1))))
                continue
            refus["n"] = 0
            data = r.json()
            # Wikipédia peut aussi répondre normalement, mais avec un message d'erreur dans le contenu
            if "error" in data:
                if data["error"].get("code") in ("maxlag", "ratelimited", "cirrussearch-too-busy-error"):
                    time.sleep(10 * (essai + 1))
                    continue
                raise RuntimeError(f"API : {data['error']}")
            time.sleep(PAUSE)
            return data
        raise RuntimeError("API : échec après plusieurs essais")
    return api


def lire_pages_ok(chemin):
    """Lit le résultat du scraper et renvoie {joueur: numéro de la version à T}, pour les pages valides."""
    pages = {}
    with open(chemin, encoding="utf-8") as f:
        for ligne in f:
            if ligne.strip():
                r = json.loads(ligne)
                if r.get("status") == "ok" and r.get("revid_T"):
                    pages[r["player_id"]] = int(r["revid_T"])   # la dernière ligne d'un joueur l'emporte
    return pages


def deja_faits(chemin):
    """Liste les joueurs dont les liens sont déjà relevés : permet de reprendre après un arrêt."""
    faits = set()
    if Path(chemin).exists():
        with open(chemin, encoding="utf-8") as f:
            for ligne in f:
                if ligne.strip():
                    faits.add(json.loads(ligne)["player_id"])
    return faits


def etape_wikitexte(api, pages, sortie):
    """ÉTAPE 1 : télécharge le code source des pages à la date T, et enregistre leurs liens.

    On demande 50 pages par requête au lieu d'une : environ 100 requêtes suffisent pour 5 000 joueurs.
    """
    faits = deja_faits(sortie)
    a_faire = [(pid, rev) for pid, rev in pages.items() if pid not in faits]
    print(f"{len(pages)} pages valides, {len(pages) - len(a_faire)} déjà traitées, {len(a_faire)} à télécharger "
          f"({(len(a_faire) + LOT - 1) // LOT} requêtes).")
    with open(sortie, "a", encoding="utf-8") as f:
        for debut in range(0, len(a_faire), LOT):
            lot = a_faire[debut:debut + LOT]
            # Les numéros de version sont réunis dans une seule question, séparés par « | »
            data = api({"action": "query", "prop": "revisions", "rvprop": "ids|content", "rvslots": "main",
                        "revids": "|".join(str(rev) for _, rev in lot)})
            # Wikipédia ne répond pas forcément dans l'ordre demandé : on range chaque texte par numéro de version
            contenus = {}
            for page in data.get("query", {}).get("pages", []):
                for rev in page.get("revisions", []):
                    contenu = rev.get("slots", {}).get("main", {}).get("content")
                    if contenu is not None:
                        contenus[rev["revid"]] = contenu
            # Puis on reprend nos joueurs un par un, et on écrit une ligne pour chacun
            manquants = 0
            for pid, rev in lot:
                if rev not in contenus:              # révision supprimée / masquée : on la signale et on passe
                    manquants += 1
                    continue
                liens = liens_du_wikitexte(contenus[rev])
                f.write(json.dumps({"player_id": pid, "revid_T": rev, "n_links": len(liens), "links": liens},
                                   ensure_ascii=False) + "\n")
            f.flush()
            print(f"  {min(debut + LOT, len(a_faire))}/{len(a_faire)}" + (f"  ({manquants} révisions introuvables)" if manquants else ""))


def etape_redirections(api, chemin_liens, sortie, min_occ):
    """ÉTAPE 2 : cherche les pages qui portent plusieurs noms.

    « Manchester United » renvoie automatiquement vers « Manchester United F.C. ». Sans cette étape, deux joueurs
    du même club sembleraient liés à deux clubs différents.
    Écrit un tableau « de, vers », utilisé ensuite par link_analysis/graphe_liens.py.
    """
    # Une page liée par un seul joueur ne relie personne : on ne vérifie que celles liées par min_occ joueurs ou plus
    compte = Counter()
    with open(chemin_liens, encoding="utf-8") as f:
        for ligne in f:
            if ligne.strip():
                compte.update(set(json.loads(ligne)["links"]))
    titres = sorted(t for t, c in compte.items() if c >= min_occ)
    # On saute les titres déjà vérifiés lors d'une exécution précédente
    connus = set()
    if Path(sortie).exists():
        with open(sortie, encoding="utf-8") as f:
            connus = {row["de"] for row in csv.DictReader(f)}
    a_faire = [t for t in titres if t not in connus]
    print(f"Redirections : {len(titres)} titres liés par >= {min_occ} joueurs, {len(a_faire)} à vérifier "
          f"({(len(a_faire) + LOT - 1) // LOT} requêtes).")
    nouveau = not Path(sortie).exists()
    with open(sortie, "a", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        if nouveau:
            w.writerow(["de", "vers"])
        for debut in range(0, len(a_faire), LOT):
            lot = a_faire[debut:debut + LOT]
            q = api({"action": "query", "titles": "|".join(lot), "redirects": 1}).get("query", {})
            # norm : corrections d'écriture faites par Wikipédia ; redir : vraies redirections vers une autre page
            norm = {d["from"]: d["to"] for d in q.get("normalized", [])}
            redir = {d["from"]: d["to"] for d in q.get("redirects", [])}
            for t in lot:
                cible = norm.get(t, t)
                for _ in range(3):                           # chaînes de redirections courtes
                    cible = redir.get(cible, cible)
                w.writerow([t, cible])                       # de == vers si ce n'est pas une redirection
            f.flush()
            print(f"  {min(debut + LOT, len(a_faire))}/{len(a_faire)}")


def main():
    """Lit les options données dans le terminal, puis lance l'étape 1 et, si on le demande, l'étape 2."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jsonl", help="data/wiki_T.jsonl (sortie du scraper)")
    ap.add_argument("--contact", required=True, help="adresse e-mail pour le User-Agent (règle de Wikimédia)")
    ap.add_argument("--sortie", default="data/wiki_T_liens.jsonl")
    ap.add_argument("--resoudre-redirections", action="store_true")
    ap.add_argument("--redirections", default="data/redirections.csv")
    ap.add_argument("--min-occurrences", type=int, default=2)
    a = ap.parse_args()

    api = fabriquer_api(a.contact)
    etape_wikitexte(api, lire_pages_ok(a.jsonl), a.sortie)
    if a.resoudre_redirections:
        etape_redirections(api, a.sortie, a.redirections, a.min_occurrences)
    print("Terminé.")


if __name__ == "__main__":
    main()
