"""
Consultations des pages Wikipédia des joueurs : l'attention du public AVANT la date T.

Source : API officielle de Wikimedia (pageviews), données sous licence CC0.
Pour chaque joueur, on demande le nombre de visites humaines (agent=user, sans les robots) de sa page
en anglais, mois par mois, de juin 2024 à mai 2025 : les 12 mois avant T, comme les variables de la baseline.

QUATRE VARIABLES, fixées avant de voir les résultats :
  vues_log_12m    logarithme des visites sur 12 mois : la notoriété
  vues_log_3m     logarithme des visites sur les 3 derniers mois (mars à mai 2025) : l'attention récente
  vues_evolution  visites mensuelles moyennes des 3 derniers mois comparées aux 9 précédents (en log) :
                  > 0 l'attention monte, < 0 elle baisse
  vues_pic        plus gros mois comparé au mois moyen (en log) : un événement ponctuel ?

LIMITE : les visites sont comptées sous le titre de la page à l'époque. Si une page a été renommée depuis,
ses anciennes visites sont sous l'ancien titre. Une page sans aucune visite connue est traitée comme manquante.
Si une page a été créée pendant l'année, ses premiers mois valent 0 et vues_evolution paraît très élevée.

    python scraping/consultations_wikipedia.py --contact prenom.nom@exemple.be --essai 10
    caffeinate -i python scraping/consultations_wikipedia.py --contact prenom.nom@exemple.be
Reprise automatique après un arrêt.
"""
import argparse
import json
import sys
import time
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests

URL = "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/user/{}/monthly/{}/{}"
DEBUT, FIN = "2024060100", "2025053100"
MOIS = [f"2024{m:02d}" for m in range(6, 13)] + [f"2025{m:02d}" for m in range(1, 6)]
PAUSE = 0.2                                      # une seule requête à la fois, puis une courte pause


def visites(session, titre, essais=6):
    """Visites mensuelles d'une page : {mois: nombre}. Dictionnaire vide si l'API ne connaît aucune visite."""
    url = URL.format(quote(titre.replace(" ", "_"), safe=""), DEBUT, FIN)
    # En cas de coupure ou de serveur occupé, on attend de plus en plus longtemps et on recommence.
    for essai in range(essais):
        try:
            r = session.get(url, timeout=30)
        except requests.RequestException:
            time.sleep(5 * (essai + 1))
            continue
        if r.status_code == 404:                 # aucune visite enregistrée sous ce titre
            return {}
        if r.status_code == 403:
            sys.exit("ARRÊT : accès refusé (403). Attendre une heure avant de relancer : la reprise est automatique.")
        if r.status_code == 429 or r.status_code >= 500:
            attente = r.headers.get("Retry-After", "")
            time.sleep(int(attente) if attente.isdigit() else 10 * (essai + 1))
            continue
        r.raise_for_status()
        v = {i["timestamp"][:6]: int(i["views"]) for i in r.json()["items"]}
        # Sécurité anti-fuite : on refuse tout mois en dehors de juin 2024 - mai 2025.
        assert set(v) <= set(MOIS), f"mois hors de la période avant T : {set(v) - set(MOIS)}"
        return v
    raise RuntimeError("pas de réponse après plusieurs essais")


def variables(m):
    """m : tableau joueurs x 12 mois, du plus ancien au plus récent."""
    total = m.sum(axis=1)
    # log1p(x) = log(1 + x) : resserre les écarts (10 millions contre 100 visites) et accepte zéro.
    recent, avant = m[:, -3:].mean(axis=1), m[:, :-3].mean(axis=1)
    f = pd.DataFrame({"vues_log_12m": np.log1p(total),
                      "vues_log_3m": np.log1p(m[:, -3:].sum(axis=1)),
                      "vues_evolution": np.log1p(recent) - np.log1p(avant),
                      "vues_pic": np.log1p(m.max(axis=1)) - np.log1p(m.mean(axis=1))})
    # Aucune visite connue : on ne sait pas, donc valeur manquante plutôt que zéro.
    f[total == 0] = np.nan
    return f


def main():
    """Demande les visites de chaque joueur, les enregistre au fur et à mesure, puis calcule les 4 variables."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--contact", required=True, help="adresse pour s'identifier (demandé par Wikimedia)")
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--essai", type=int, help="N joueurs seulement, sans rien enregistrer")
    a = ap.parse_args()
    session = requests.Session()
    session.headers["User-Agent"] = f"WebMiningUCLouvain/1.0 ({a.contact}) python-requests/{requests.__version__}"

    pages = []
    with open(a.data / "wiki_T_corrige.jsonl", encoding="utf-8") as f:
        for ligne in f:
            r = json.loads(ligne)
            if r["status"] == "ok":
                pages.append((r["player_id"], r["title"]))

    # Mode essai : quelques joueurs répartis dans la liste, pour vérifier et estimer la durée.
    if a.essai:
        pas = max(1, len(pages) // a.essai)
        t0 = time.time()
        for _, titre in pages[::pas][:a.essai]:
            v = visites(session, titre)
            print(f"  {titre:45.45s} {len(v):2d} mois sur 12 | {sum(v.values()):9,d} visites".replace(",", " "))
            time.sleep(PAUSE)
        print(f"Durée estimée pour les {len(pages)} joueurs : {(time.time() - t0) / a.essai * len(pages) / 60:.0f} min")
        return

    # Journal : une ligne par joueur déjà traité. Si on relance le script, on saute ces joueurs.
    journal = a.data / "consultations.jsonl"
    fait = {}
    if journal.exists():
        for ligne in open(journal, encoding="utf-8"):
            try:
                r = json.loads(ligne)
            except json.JSONDecodeError:         # dernière ligne coupée par un arrêt
                continue
            fait[(r["player_id"], r["title"])] = r["vues"]
    a_faire = [p for p in pages if p not in fait]
    print(f"{len(pages)} joueurs, {len(pages) - len(a_faire)} déjà faits, {len(a_faire)} à traiter")
    t0, erreurs = time.time(), 0
    with open(journal, "a", encoding="utf-8") as f:
        f.write("\n" if journal.stat().st_size else "")
        for i, (pid, titre) in enumerate(a_faire, 1):
            try:
                fait[(pid, titre)] = visites(session, titre)
                f.write(json.dumps({"player_id": pid, "title": titre, "vues": fait[(pid, titre)]}, ensure_ascii=False) + "\n")
                f.flush()
            except (RuntimeError, requests.RequestException) as e:
                erreurs += 1
                print("erreur", titre, e)
            if i % 250 == 0 or i == len(a_faire):
                print(f"{i}/{len(a_faire)}  (reste ~{(time.time() - t0) / i * (len(a_faire) - i) / 60:.0f} min)", flush=True)
            time.sleep(PAUSE)
    if erreurs:
        sys.exit(f"{erreurs} joueurs en erreur : relance la même commande pour les retenter.")

    # Tableau joueurs x 12 mois. Un mois absent de la réponse compte pour 0 visite.
    m = np.array([[fait[p].get(k, 0) for k in MOIS] for p in pages], dtype=float)
    ids = pd.DataFrame({"player_id": [p[0] for p in pages]})
    pd.concat([ids, pd.DataFrame(m.astype(int), columns=[f"vues_{k}" for k in MOIS])], axis=1).to_csv(a.data / "consultations_mensuelles.csv", index=False)
    x = pd.concat([ids, variables(m)], axis=1)
    x.to_csv(a.data / "consultations_variables.csv", index=False)

    print(f"\n=== Bilan ===\nJoueurs sans aucune visite connue : {(m.sum(1) == 0).sum()}")
    print(f"Visites sur 12 mois : médiane {np.median(m.sum(1)):.0f}, maximum {m.sum(1).max():.0f}")
    j = x.merge(pd.read_csv(a.data / "donnees_propres.csv")[["player_id", "name", "log_valeur_avant_T"]], on="player_id")
    j["total"] = m.sum(1)
    print("Les plus consultés :", ", ".join(j.nlargest(5, "total")["name"]))
    print("Lien avec la valeur à T (Spearman) :", ", ".join(
        f"{c} {j[c].corr(j['log_valeur_avant_T'], method='spearman'):+.2f}" for c in x.columns[1:]))
    print("Écrit : consultations_mensuelles.csv et consultations_variables.csv")


if __name__ == "__main__":
    main()
