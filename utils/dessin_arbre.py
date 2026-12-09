"""Dessin d'un arbre de décision et règles SI … ALORS …, communs à C4.5 et CART.

Chaque modèle transforme son arbre en nœuds simples (des dict), puis appelle dessiner() et regles() :

    {"effectifs": [12, 3],               # nombre de lignes de chaque classe dans ce nœud
     "attribut": "price",                # None pour une feuille
     "mesure": "GainRatio = 0.162",      # ce qui a servi à choisir la coupure (C4.5 : GainRatio, CART : Gini)
     "enfants": [("<= 3552500", noeud), ("> 3552500", noeud)]}   # (condition, nœud enfant)
"""

import io
import base64
import matplotlib
matplotlib.use("Agg")                 # dessin sans fenetre (le serveur Flask n'a pas d'ecran)
import matplotlib.pyplot as plt
import numpy as np


def nombre(x):
    """3552500.0 -> 3552500 ; 0.4567 -> 0.457 (pour lire les seuils)."""
    return f"{x:.0f}" if abs(x) >= 100 or float(x).is_integer() else f"{x:.3g}"


def _lignes(n):
    return f"{n} ligne{'s' if n > 1 else ''}"


def profondeur(noeud):
    return 1 + max(profondeur(e) for _, e in noeud["enfants"]) if noeud["enfants"] else 0


def regles(racine, classes):
    """Une règle « SI … ALORS … » par feuille, en suivant les conditions depuis la racine."""
    sortie = []

    def parcourir(noeud, conditions):
        if not noeud["enfants"]:
            e = np.asarray(noeud["effectifs"])
            k, total = int(e.argmax()), int(e.sum())
            pourcent = round(100 * e[k] / total) if total else 0
            si = " ET ".join(conditions) if conditions else "(toujours)"
            sortie.append(f"SI {si}\n   ALORS {classes[k]}  ({_lignes(total)}, {pourcent} %)")
            return
        for condition, enfant in noeud["enfants"]:
            parcourir(enfant, conditions + [f"{noeud['attribut']} {condition}"])

    parcourir(racine, [])
    return sortie


def dessiner(racine, classes, niveaux=3):
    """Dessine les premiers niveaux de l'arbre avec matplotlib et renvoie l'image PNG en base64.

    Nœud interne : attribut choisi + mesure (GainRatio ou Gini) + nombre de lignes et classe majoritaire.
    Feuille : classe prédite + nombre de lignes + pourcentage de la classe majoritaire.
    La couleur est celle de la classe majoritaire : plus la boîte est foncée, plus le nœud est pur.
    Un nœud qui continue plus bas que le dessin a un contour en pointillés et « (suite …) ».
    """
    couleurs = plt.get_cmap("tab10").colors
    k = len(classes)

    # 1. position de chaque nœud : les feuilles dessinées sont placées de gauche à droite,
    #    un nœud interne est au milieu de ses enfants
    positions, aretes = [], []
    compteur = [0]

    def placer(noeud, prof):
        coupe = bool(noeud["enfants"]) and prof >= niveaux        # nœud non développé dans le dessin
        if not noeud["enfants"] or coupe:
            x = compteur[0]
            compteur[0] += 1
        else:
            enfants = [(condition, placer(enfant, prof + 1)) for condition, enfant in noeud["enfants"]]
            xs = [xe for _, xe in enfants]
            x = (min(xs) + max(xs)) / 2
            for condition, xe in enfants:
                aretes.append((x, -prof, xe, -prof - 1, condition))
        positions.append((x, -prof, noeud, coupe))
        return x

    placer(racine, 0)
    n_feuilles = compteur[0]
    prof_dessinee = -min(p[1] for p in positions)

    largeur = min(max(8, 2.3 * n_feuilles), 30)
    hauteur = max(3.5, 2.3 * (prof_dessinee + 1))
    fig, ax = plt.subplots(figsize=(largeur, hauteur))
    ax.axis("off")

    # 2. les branches avec leur condition
    for x1, y1, x2, y2, condition in aretes:
        ax.plot([x1, x2], [y1 - 0.18, y2 + 0.18], color="#9aa0a6", lw=1.2, zorder=1)
        ax.text((x1 + x2) / 2, (y1 + y2) / 2, condition, ha="center", va="center", fontsize=8.5,
                color="#3c4043", zorder=3, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none"))

    # 3. les boîtes
    for x, y, noeud, coupe in positions:
        e = np.asarray(noeud["effectifs"], dtype=float)
        total = int(round(e.sum()))
        c = int(e.argmax())
        purete = e[c] / e.sum() if e.sum() else 0
        intensite = (purete - 1 / k) / (1 - 1 / k) if k > 1 else 1      # 0 = mélangé, 1 = pur
        fond = tuple(1 - (1 - v) * (0.15 + 0.6 * intensite) for v in couleurs[c % 10])
        feuille = not noeud["enfants"]
        if feuille or coupe:
            texte = f"{classes[c]}\n{_lignes(total)} · {round(100 * purete)} %"
            if coupe:
                texte += "\n(suite …)"
        else:
            texte = f"{noeud['attribut']}\n{noeud['mesure']}\n{_lignes(total)} · {classes[c]}"
        ax.text(x, y, texte, ha="center", va="center", fontsize=9, zorder=4,
                fontweight="bold" if feuille else "normal",
                bbox=dict(boxstyle="round,pad=0.45", fc=fond, ec=couleurs[c % 10],
                          lw=1.4, ls="--" if coupe else "-"))

    ax.set_xlim(-0.7, n_feuilles - 0.3)
    ax.set_ylim(-prof_dessinee - 0.6, 0.6)
    # légende : une couleur par classe
    for i, classe in enumerate(classes):
        ax.scatter([], [], s=90, marker="s", color=couleurs[i % 10], label=str(classe))
    ax.legend(loc="upper left", bbox_to_anchor=(0, 1.08), ncol=min(k, 6), frameon=False, fontsize=9)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=110)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("utf-8")
