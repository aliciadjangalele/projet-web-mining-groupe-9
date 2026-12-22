"""
Fine-tuning de BERT sur NOTRE tâche : lire la page d'un joueur (à la date T) et prédire sa valeur.

Modèle : distilbert-base-uncased, équivalent anglais du DistilCamemBERT de l'exercice 12 du cours.

DEUX NOTES sont apprises en même temps, puis utilisées comme deux colonnes du modèle enrichi :
  bert_ft_valeur     le logarithme de la valeur cible ;
  bert_ft_evolution  la hausse ou la baisse entre la date T et la cible, c'est-à-dire ce que la baseline ne sait pas.

PAS DE FUITE :
  - joueurs du TEST : notés par un modèle qui n'a appris que sur le train ;
  - joueurs du TRAIN : coupés en 5 blocs (les mêmes que la validation croisée de la baseline). Chaque joueur est noté
    par un modèle qui n'a PAS vu son bloc, donc jamais sa propre réponse. D'où 5 + 1 = 6 entraînements.
On garde les notes et non les 768 nombres de BERT : les 6 modèles ne rangent pas leurs nombres dans le même ordre,
on ne pourrait donc pas les mélanger dans une même colonne.

Le nom du joueur est remplacé par « the player », comme il est retiré pour TF-IDF et Doc2Vec.

    python text_mining/fine_tune_bert.py --essai 200                 # mesure la durée, n'écrit rien d'utile
    caffeinate -i python text_mining/fine_tune_bert.py               # complet : écrit data/fine_tuning_bert/texte_bert_ft.csv
    caffeinate -i python text_mining/fine_tune_bert.py --mode gele   # pour comparer : BERT figé, seule la sortie apprend
Le script reprend au bloc suivant s'il est interrompu.
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import KFold
from transformers import AutoModel, AutoTokenizer

from variables_texte import _TOKEN, mots_du_nom, sans_accent

CIBLES = ["bert_ft_valeur", "bert_ft_evolution"]
APPAREIL = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def masquer_nom(texte, noms):
    """« Kylian Mbappé scored. Mbappé then... » -> « the player scored. the player then... »"""
    nom = {m for m in mots_du_nom(noms) if len(m) > 1}
    masque = _TOKEN.sub(lambda m: "\0" if sans_accent(m.group().lower()) in nom else m.group(), texte)
    return re.sub(r"\0(?:[\s\-'.]*\0)*", "the player", masque)


class BertNote(torch.nn.Module):
    """BERT + moyenne des mots (comme dans le cours) + une couche qui donne les deux notes."""

    def __init__(self, nom_modele, mode):
        """Charge BERT déjà pré-entraîné, ajoute la couche de sortie, et choisit ce qui a le droit d'apprendre.

        mode total : tout BERT ; partiel : sa dernière couche ; gele : BERT ne bouge pas, seule la sortie apprend."""
        super().__init__()
        options = {"attn_implementation": "eager"} if APPAREIL == "mps" else {}
        self.bert = AutoModel.from_pretrained(nom_modele, **options)
        self.sortie = torch.nn.Sequential(torch.nn.Dropout(0.1), torch.nn.Linear(self.bert.config.hidden_size, len(CIBLES)))
        if mode != "total":
            for p in self.bert.parameters():
                p.requires_grad = False
        if mode == "partiel":                                   # seule la dernière couche de BERT apprend
            for p in self.bert.transformer.layer[-1].parameters():
                p.requires_grad = True

    def forward(self, lot):
        """Passage d'un lot de pages dans le modèle : textes -> BERT -> moyenne des mots -> deux notes."""
        # h : un vecteur de 768 nombres par morceau de mot. m vaut 1 pour un vrai mot, 0 pour le remplissage.
        # On fait la moyenne des vrais mots seulement.
        h = self.bert(**lot).last_hidden_state
        m = lot["attention_mask"].unsqueeze(-1).float()
        return self.sortie((h * m).sum(1) / m.sum(1).clamp(min=1))


def lots(indices, longueurs, taille, rng=None):
    """Regroupe des pages de longueurs proches (moins de remplissage, donc plus rapide)."""
    if rng is None:
        ordre = indices[np.argsort(longueurs[indices])]
        return [ordre[i:i + taille] for i in range(0, len(ordre), taille)]
    # Pour apprendre, l'ordre doit rester aléatoire : on mélange, on prend 20 lots de pages à la fois,
    # on trie seulement à l'intérieur, puis on mélange les lots.
    melange = rng.permutation(indices)
    paquets = []
    for i in range(0, len(melange), taille * 20):
        bloc = melange[i:i + taille * 20]
        bloc = bloc[np.argsort(longueurs[bloc])]
        paquets += [bloc[k:k + taille] for k in range(0, len(bloc), taille)]
    return [paquets[k] for k in rng.permutation(len(paquets))]


def entrainer_et_noter(a, tok, encodes, longueurs, Y, app, a_noter, titre):
    """Apprend sur `app`, renvoie les notes des joueurs `a_noter` (dans l'unité d'origine)."""
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    moy, ect = Y[app].mean(0), Y[app].std(0)                    # normalisation apprise sur `app` seulement
    # Les deux cibles sont mises à la même échelle, sinon la plus dispersée compterait plus que l'autre.
    cible = torch.tensor((Y - moy) / ect, dtype=torch.float32)
    modele = BertNote(a.modele, a.mode).to(APPAREIL)

    def preparer(ix):
        """Met les pages d'un lot à la même longueur (on complète les plus courtes) et les envoie sur l'appareil."""
        return tok.pad([encodes[i] for i in ix], return_tensors="pt").to(APPAREIL)

    # Deux vitesses : la couche de sortie part de zéro et apprend vite (1e-3) ; BERT sait déjà lire l'anglais,
    # on le modifie donc très doucement (2e-5) pour ne pas effacer ce qu'il sait.
    groupes = [{"params": modele.sortie.parameters(), "lr": 1e-3}]
    bert = [p for p in modele.bert.parameters() if p.requires_grad]
    if bert:
        groupes.append({"params": bert, "lr": a.lr})
    opt = torch.optim.AdamW(groupes, weight_decay=0.01)
    total = a.epoques * int(np.ceil(len(app) / a.lot))
    # Vitesse d'apprentissage : elle monte pendant les 10 premiers % des pas, puis redescend jusqu'à 0.
    chauffe = max(1, total // 10)
    plan = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / chauffe, max(0.0, (total - s) / max(1, total - chauffe))))
    pas, t0 = 0, time.time()
    for ep in range(a.epoques):
        modele.train()
        pertes = []
        for ix in lots(app, longueurs, a.lot, rng):
            # Un pas d'apprentissage : prédire, mesurer l'erreur, calculer dans quel sens corriger (backward),
            # limiter la taille de la correction (clip), puis corriger (step).
            perte = torch.nn.functional.mse_loss(modele(preparer(ix)), cible[torch.as_tensor(ix)].to(APPAREIL))
            opt.zero_grad()
            perte.backward()
            torch.nn.utils.clip_grad_norm_(modele.parameters(), 1.0)
            opt.step()
            plan.step()
            pertes.append(perte.item())
            pas += 1
            if pas % 50 == 0:
                print(f"   {titre} : {pas}/{total} pas, reste ~{(time.time() - t0) / pas * (total - pas) / 60:.1f} min", flush=True)
        print(f"   {titre} : lecture {ep + 1}/{a.epoques} terminée, erreur d'apprentissage {np.mean(pertes):.3f}", flush=True)
    duree = time.time() - t0

    # Fin de l'apprentissage : le modèle ne change plus, il note les joueurs demandés.
    modele.eval()
    notes = np.zeros((len(Y), len(CIBLES)), dtype=np.float64)
    with torch.no_grad():
        for ix in lots(a_noter, longueurs, a.lot * 2):
            notes[ix] = modele(preparer(ix)).float().cpu().numpy()
    del modele, opt
    if APPAREIL == "mps":
        torch.mps.empty_cache()
    # On annule la mise à l'échelle pour revenir aux unités de départ.
    return notes[a_noter] * ect + moy, duree / total


def rmse(y, p):
    """Erreur typique : racine de la moyenne des erreurs au carré."""
    return float(np.sqrt(np.mean((y - p) ** 2)))


def main():
    """Prépare les pages et les 5 blocs, fait les 6 entraînements, puis écrit les notes de tous les joueurs."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--jsonl", default="wiki_T_corrige.jsonl")
    ap.add_argument("--modele", default="distilbert-base-uncased")
    ap.add_argument("--mode", choices=["total", "partiel", "gele"], default="total")
    ap.add_argument("--epoques", type=int, default=3)
    ap.add_argument("--lot", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5, help="comme dans le cours")
    ap.add_argument("--longueur", type=int, default=256, help="nombre maximal de morceaux de mots lus (cours : 256)")
    ap.add_argument("--essai", type=int, help="apprendre sur N pages seulement, pour mesurer la durée")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    pages = []
    with open(a.data / a.jsonl, encoding="utf-8") as f:
        for ligne in f:
            r = json.loads(ligne)
            if r["status"] == "ok":
                pages.append({"player_id": r["player_id"], "texte": masquer_nom(r["text"], f"{r['name']} {r['title']}")})
    base = pd.read_csv(a.data / "donnees_propres.csv")[["player_id", "log_valeur_cible", "log_valeur_avant_T"]]
    d = pd.DataFrame(pages).merge(base, on="player_id", validate="one_to_one")
    # Deux cibles : la valeur (en log), et son évolution depuis T.
    Y = np.column_stack([d["log_valeur_cible"], d["log_valeur_cible"] - d["log_valeur_avant_T"]])

    ids_train = pd.read_csv(a.data / "ids_train.csv")["player_id"].to_numpy()
    bloc = {}
    for k, (_, v) in enumerate(KFold(5, shuffle=True, random_state=42).split(ids_train)):      # blocs de la baseline
        bloc.update(dict.fromkeys(ids_train[v], k))
    d["bloc"] = d["player_id"].map(bloc)                         # vide pour les joueurs du test
    train = np.where(d["bloc"].notna())[0]
    test = np.where(d["bloc"].isna())[0]
    print(f"Appareil : {APPAREIL} | mode : {a.mode} | train : {len(train)} pages | test : {len(test)} pages")

    tok = AutoTokenizer.from_pretrained(a.modele)
    # Le texte est coupé en morceaux de mots ; seuls les 256 premiers sont lus (surtout l'introduction).
    enc = tok(d["texte"].tolist(), truncation=True, max_length=a.longueur)
    encodes = [{"input_ids": enc["input_ids"][i], "attention_mask": enc["attention_mask"][i]} for i in range(len(d))]
    longueurs = np.array([len(e["input_ids"]) for e in encodes])
    print(f"Pages coupées à {a.longueur} morceaux de mots : {(longueurs >= a.longueur).mean():.0%}")

    if a.essai:
        # Mode essai : un petit entraînement, juste pour estimer la durée totale.
        app = np.random.default_rng(a.seed).choice(train, min(a.essai, len(train)), replace=False)
        _, s = entrainer_et_noter(a, tok, encodes, longueurs, Y, app, test[:50], "essai")
        total = a.epoques * (5 * np.ceil(len(train) * 0.8 / a.lot) + np.ceil(len(train) / a.lot))
        print(f"\n{s:.2f} s par pas -> durée estimée du calcul complet : {s * total / 60:.0f} min ({int(total)} pas)")
        return

    cache = a.data / "texte" / f"bert_ft_{a.mode}"
    cache.mkdir(parents=True, exist_ok=True)
    notes = np.full((len(d), len(CIBLES)), np.nan)
    # k = 0 à 4 : on apprend sur 4 blocs et on note le 5e. k = 5 : on apprend sur tout le train et on note le test.
    # Chaque joueur est donc noté par un modèle qui ne l'a jamais vu.
    for k in range(6):
        if k < 5:
            app, a_noter, titre = train[d["bloc"].to_numpy()[train] != k], train[d["bloc"].to_numpy()[train] == k], f"bloc {k + 1}/5"
        else:
            app, a_noter, titre = train, test, "modèle final (pour le test)"
        # le nom du fichier contient les réglages : changer un réglage ne réutilise pas d'anciennes notes
        fichier = cache / f"{k}_e{a.epoques}_l{a.longueur}_lr{a.lr}_n{len(app)}.csv"
        if fichier.exists():
            n = pd.read_csv(fichier).set_index("player_id").loc[d["player_id"].to_numpy()[a_noter], CIBLES].to_numpy()
            print(f"   {titre} : déjà fait")
        else:
            n, _ = entrainer_et_noter(a, tok, encodes, longueurs, Y, app, a_noter, titre)
            pd.DataFrame(n, columns=CIBLES).assign(player_id=d["player_id"].to_numpy()[a_noter]).to_csv(fichier, index=False)
        notes[a_noter] = n
    assert not np.isnan(notes).any()

    print(f"\n=== Qualité des notes sur le train (joueurs jamais vus par le modèle qui les note), mode {a.mode} ===")
    for i, (c, nom) in enumerate(zip(CIBLES, ["valeur", "évolution"])):
        y = Y[train, i]
        print(f"  {nom:10s} RMSE {rmse(y, notes[train, i]):.4f} | en répondant toujours la moyenne : {y.std():.4f}"
              f" | corrélation {np.corrcoef(y, notes[train, i])[0, 1]:.2f}")
    (a.data / "fine_tuning_bert").mkdir(exist_ok=True)
    sortie = a.data / "fine_tuning_bert" / ("texte_bert_ft.csv" if a.mode == "total" else f"comparaison_bert_{a.mode}.csv")
    pd.DataFrame(notes, columns=CIBLES).assign(player_id=d["player_id"]).to_csv(sortie, index=False)
    print("Écrit :", sortie)


if __name__ == "__main__":
    main()
