"""
Contrôle automatique de TOUTES les correspondances joueur <-> page Wikipédia (sans internet).

Deux indices, cherchés dans la page lue à la date T :
  - DATE : la date de naissance complète (jour, mois, année) figure au début du texte ;
  - NOM  : un mot du nom du joueur se retrouve dans le titre de la page (à l'accent ou à une lettre près).

  date oui              -> sûre
  date non, nom oui     -> à regarder (date différente selon les sources, ou homonyme)
  date non, nom non     -> fausse

POURQUOI CE CONTRÔLE : 30 pages relues à la main ne suffisent pas pour repérer des erreurs rares. En construisant le
graphe, on a vu que 8 pages étaient attribuées à deux joueurs. Ici, on vérifie donc toutes les pages.

Sortie : data/controle_automatique.csv, lu ensuite par scraping/corriger_jointure.py.

    python scraping/verifier_jointure.py
"""
import collections
import difflib
import json
import re
import unicodedata

import pandas as pd

MOIS = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
        "October", "November", "December"]
# Lettres que la fonction simplifier() ne saurait pas ramener seule à une lettre simple (« ø » n'est pas un « o » accentué)
LETTRES = str.maketrans({"ø": "o", "ł": "l", "đ": "d", "ð": "d", "ı": "i", "ß": "ss", "æ": "ae", "œ": "oe", "þ": "th"})


def simplifier(s):
    """Met un texte en minuscules et sans accents, pour comparer des noms : « Østrøm » -> « ostrom ».

    normalize("NFKD") sépare chaque lettre de son accent ; on enlève ensuite les accents.
    """
    s = unicodedata.normalize("NFKD", str(s).lower().translate(LETTRES))
    return "".join(c for c in s if not unicodedata.combining(c))


def date_trouvee(texte, naissance):
    """Dit si la date de naissance COMPLÈTE du joueur figure au début de la page (1 500 premiers caractères).

    C'est l'indice le plus fiable : deux footballeurs peuvent avoir le même nom, rarement la même date de naissance.
    On accepte les deux écritures anglaises : « 7 December 1991 » et « December 7, 1991 ».
    """
    j, m, a = naissance.day, MOIS[naissance.month - 1], naissance.year
    motif = rf"\b(0?{j}\s+{m},?\s+{a}|{m}\s+0?{j}\s*,?\s+{a})\b"
    return re.search(motif, re.sub(r"\s+", " ", texte[:1500]), re.I) is not None


def nom_trouve(nom, titre):
    """Dit si au moins un mot du nom du joueur se retrouve dans le titre de la page.

    On ignore les précisions entre parenthèses, « (footballer) », et les mots de moins de 3 lettres.
    On accepte une petite différence (ressemblance d'au moins 80 %), car un même nom s'écrit de plusieurs façons
    dans notre alphabet : « Karavaev » et « Karavayev ».
    """
    mots = lambda s: [m for m in re.findall(r"[^\W\d_]+", simplifier(re.sub(r"\(.*?\)", " ", s))) if len(m) >= 3]
    t = mots(titre)
    return any(difflib.SequenceMatcher(None, x, y).ratio() >= 0.8 for x in mots(nom) for y in t)


def main():
    """Contrôle chaque joueur, enregistre les verdicts et affiche un résumé."""
    joueurs = pd.read_csv("data/donnees_propres.csv", parse_dates=["date_of_birth"]).set_index("player_id")
    # Un joueur retenté a plusieurs lignes dans le fichier : on garde la dernière
    dernier = {}
    with open("data/wiki_T.jsonl", encoding="utf-8") as f:
        for ligne in f:
            r = json.loads(ligne)
            dernier[r["player_id"]] = r
    # Un verdict par joueur, selon la règle décrite en haut du fichier
    lignes = []
    for pid, r in dernier.items():
        x = joueurs.loc[pid]
        if r["status"] == "ok":
            d, n = date_trouvee(r["text"], x["date_of_birth"]), nom_trouve(x["name"], r["title"])
            verdict = "sure" if d else "a_regarder" if n else "fausse"
        else:
            verdict = r["status"]
        lignes.append({"player_id": pid, "name": x["name"], "title": r.get("title"), "verdict": verdict,
                       "pays": x["country_of_citizenship"], "naissance": x["date_of_birth"].date(),
                       "debut": re.sub(r"\s+", " ", r.get("text", ""))[:200]})
    v = pd.DataFrame(lignes)
    v.to_csv("data/controle_automatique.csv", index=False)
    print(v["verdict"].value_counts().to_string())
    # Quelques exemples tirés au hasard, pour juger de nos propres yeux
    for cas in ["fausse", "a_regarder"]:
        s = v[v["verdict"] == cas]
        print(f"\n--- {cas} : 12 exemples sur {len(s)}")
        for _, e in s.sample(min(12, len(s)), random_state=42).iterrows():
            print(f"  {e['name']} ({e['pays']}, {e['naissance']}) -> {e['title']}")
    # Les erreurs touchent-elles certains pays plus que d'autres ? C'est ce qui a révélé le problème du mot « soccer »
    print("\nPays les plus touchés (page fausse ou introuvable), en part des joueurs du pays :")
    g = v.assign(pb=v["verdict"].isin(["fausse", "not_found"])).groupby("pays")["pb"].agg(["sum", "count", "mean"])
    g = g[g["count"] >= 20].sort_values("mean", ascending=False).head(8)
    for p, e in g.iterrows():
        print(f"  {p:20s} {int(e['sum']):3d} sur {int(e['count']):3d}  ({e['mean']:.0%})")


if __name__ == "__main__":
    main()
