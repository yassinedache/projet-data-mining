"""Arbre de décision C4.5 (entropie, gain, SplitInfo, GainRatio).

Responsable : Lina2.

Deux versions :
- "à la main (GainRatio)" : le vrai C4.5 codé avec numpy. À chaque nœud, on calcule pour chaque attribut
  Gain = H(parent) - somme des H(enfants) pondérées, SplitInfo, puis GainRatio = Gain / SplitInfo,
  et on coupe sur l'attribut qui a le meilleur GainRatio.
    * attribut avec peu de valeurs (≤ 4, ex. mainroad 0/1) : une branche par valeur, comme au cours ;
    * attribut continu (ex. price) : on teste les seuils entre deux valeurs voisines (x <= s / x > s),
      on garde le seuil qui a le meilleur Gain, puis on calcule le GainRatio de ce seuil (comme Quinlan) ;
    * règle de Quinlan : seuls les attributs dont le Gain est au moins égal au Gain moyen sont candidats,
      et parmi eux on prend le meilleur GainRatio (sinon un seuil qui isole 1 seule ligne gagnerait).
  details() renvoie le dessin de l'arbre et les règles « SI … ALORS … ».
- "sklearn (entropy)" : DecisionTreeClassifier(criterion="entropy"). sklearn ne sait pas faire le GainRatio :
  il coupe avec le gain d'information (entropie), ce qui est proche de C4.5 (et d'ID3).
  details() renvoie l'image de l'arbre, comme pour CART.
"""

import io
import base64
import matplotlib
matplotlib.use("Agg")                 # dessin sans fenetre (le serveur Flask n'a pas d'ecran)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, plot_tree

NOM = "C4.5"
DESCRIPTION = "Arbre de décision qui choisit l'attribut avec le meilleur GainRatio."
RESPONSABLE = "Lina2"
PARAMETRES = [
    {"nom": "version", "label": "Version", "type": "choix", "choix": ["à la main (GainRatio)", "sklearn (entropy)"],
     "defaut": "à la main (GainRatio)"},
    {"nom": "max_depth", "label": "Profondeur max", "type": "entier", "min": 1, "max": 20, "pas": 1, "defaut": 5},
    {"nom": "min_samples_split", "label": "Min. lignes pour couper", "type": "entier", "min": 2, "max": 30, "pas": 1, "defaut": 2},
    {"nom": "min_samples_leaf", "label": "Min. lignes par feuille", "type": "entier", "min": 1, "max": 30, "pas": 1, "defaut": 1},
]

MAX_VALEURS_DISCRETES = 4     # au-dela de 4 valeurs, l'attribut est considere continu (coupure par seuil)
NIVEAUX_DESSINES = 3          # comme au TP2 : au-dela de 3 niveaux, l'arbre n'est plus lisible
MAX_REGLES = 30               # nombre de regles affichees dans la page


def _nombre(x):
    """3552500.0 -> 3552500 ; 0.4567 -> 0.457 (pour lire les règles)."""
    return f"{x:.0f}" if abs(x) >= 100 or float(x).is_integer() else f"{x:.3g}"


# ---------------------------------------------------------------- formules du cours

def entropie(effectifs):
    """H = - somme p * log2(p) a partir des effectifs de chaque classe."""
    effectifs = np.asarray(effectifs, dtype=float)
    n = effectifs.sum()
    if n == 0:
        return 0.0
    p = effectifs[effectifs > 0] / n
    return float(-(p * np.log2(p)).sum())


def gain_ratio(effectifs_parent, effectifs_enfants):
    """Gain = H(parent) - somme (n_i / n) * H(enfant_i) ; SplitInfo = - somme (n_i / n) * log2(n_i / n)."""
    n = sum(e.sum() for e in effectifs_enfants)
    poids = np.array([e.sum() / n for e in effectifs_enfants])
    gain = entropie(effectifs_parent) - sum(w * entropie(e) for w, e in zip(poids, effectifs_enfants))
    poids = poids[poids > 0]
    split_info = float(-(poids * np.log2(poids)).sum())
    if split_info == 0:
        return 0.0, gain
    return gain / split_info, gain


# ---------------------------------------------------------------- l'arbre C4.5 a la main

class Noeud:
    def __init__(self, effectifs, profondeur):
        self.effectifs = effectifs        # nombre de lignes de chaque classe dans ce noeud
        self.profondeur = profondeur
        self.attribut = None              # None = feuille
        self.seuil = None                 # attribut continu : x <= seuil a gauche
        self.enfants = {}                 # discret : {valeur: Noeud} ; continu : {"<=": Noeud, ">": Noeud}
        self.gain_ratio = None

    def est_feuille(self):
        return self.attribut is None


class ArbreC45:
    """C4.5 avec GainRatio. Même interface que sklearn : fit, predict, predict_proba, classes_."""

    def __init__(self, max_depth=5, min_samples_split=2, min_samples_leaf=1):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

    # ---------- apprentissage
    def fit(self, X, y):
        X = pd.DataFrame(X)
        self.colonnes = list(X.columns)
        self.classes_ = np.array(sorted(pd.Series(y).astype(str).unique()))
        y_codes = np.searchsorted(self.classes_, np.asarray(y).astype(str))
        valeurs = X.to_numpy(dtype=float)
        self.discretes = [X[c].nunique() <= MAX_VALEURS_DISCRETES for c in self.colonnes]
        self.racine = self._construire(valeurs, y_codes, 0)
        return self

    def _effectifs(self, y_codes):
        return np.bincount(y_codes, minlength=len(self.classes_))

    def _construire(self, X, y, profondeur):
        noeud = Noeud(self._effectifs(y), profondeur)
        # conditions d'arret : profondeur max, trop peu de lignes, noeud pur
        if profondeur >= self.max_depth or len(y) < self.min_samples_split or np.count_nonzero(noeud.effectifs) <= 1:
            return noeud

        candidats = []    # (gain_ratio, gain, colonne, seuil) pour chaque attribut
        for j in range(X.shape[1]):
            coupure = self._meilleure_coupure(X[:, j], y, self.discretes[j])
            if coupure and coupure[1] > 1e-12:
                candidats.append((coupure[0], coupure[1], j, coupure[2]))
        if not candidats:                                   # aucun attribut n'apporte d'information
            return noeud
        # regle de Quinlan : on garde les attributs dont le gain >= gain moyen, puis le meilleur GainRatio
        gain_moyen = np.mean([c[1] for c in candidats])
        meilleur = max((c for c in candidats if c[1] >= gain_moyen - 1e-12), key=lambda c: c[0])

        noeud.gain_ratio, _, j, seuil = meilleur
        noeud.attribut, noeud.seuil = j, seuil
        if seuil is None:                                   # une branche par valeur
            for v in np.unique(X[:, j]):
                masque = X[:, j] == v
                noeud.enfants[v] = self._construire(X[masque], y[masque], profondeur + 1)
        else:                                               # deux branches : <= seuil et > seuil
            masque = X[:, j] <= seuil
            noeud.enfants["<="] = self._construire(X[masque], y[masque], profondeur + 1)
            noeud.enfants[">"] = self._construire(X[~masque], y[~masque], profondeur + 1)
        return noeud

    def _meilleure_coupure(self, colonne, y, discret):
        """Renvoie (GainRatio, Gain, seuil) de la meilleure coupure sur cet attribut, ou None."""
        parent = self._effectifs(y)
        if discret:
            valeurs = np.unique(colonne)
            if len(valeurs) < 2:
                return None
            enfants = [self._effectifs(y[colonne == v]) for v in valeurs]
            if min(e.sum() for e in enfants) < self.min_samples_leaf:
                return None
            gr, gain = gain_ratio(parent, enfants)
            return gr, gain, None

        # attribut continu : on trie, puis on teste chaque seuil entre deux valeurs differentes
        ordre = np.argsort(colonne)
        x, y_tries = colonne[ordre], y[ordre]
        cumul = np.zeros((len(y), len(self.classes_)))
        cumul[np.arange(len(y)), y_tries] = 1
        cumul = cumul.cumsum(axis=0)                         # effectifs a gauche pour chaque position
        meilleur = None
        for i in range(self.min_samples_leaf - 1, len(y) - self.min_samples_leaf):
            if x[i] == x[i + 1]:
                continue
            gauche = cumul[i]
            droite = parent - gauche
            gr, gain = gain_ratio(parent, [gauche, droite])
            if meilleur is None or gain > meilleur[1]:      # le seuil est choisi avec le Gain
                meilleur = (gr, gain, (x[i] + x[i + 1]) / 2)
        return meilleur

    # ---------- prediction
    def _feuille(self, ligne):
        noeud = self.racine
        while not noeud.est_feuille():
            v = ligne[noeud.attribut]
            if np.isnan(v):
                break                                       # valeur manquante : on s'arrete ici
            if noeud.seuil is None:
                if v not in noeud.enfants:
                    break                                   # valeur jamais vue dans le train
                noeud = noeud.enfants[v]
            else:
                noeud = noeud.enfants["<="] if v <= noeud.seuil else noeud.enfants[">"]
        return noeud

    def predict_proba(self, X):
        X = pd.DataFrame(X)[self.colonnes].to_numpy(dtype=float)
        sortie = np.zeros((len(X), len(self.classes_)))
        for i, ligne in enumerate(X):
            e = self._feuille(ligne).effectifs
            sortie[i] = e / e.sum()
        return sortie

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]

    # ---------- infos sur l'arbre (meme noms que sklearn)
    def get_depth(self):
        def prof(n):
            return 0 if n.est_feuille() else 1 + max(prof(e) for e in n.enfants.values())
        return prof(self.racine)

    def get_n_leaves(self):
        def nb(n):
            return 1 if n.est_feuille() else sum(nb(e) for e in n.enfants.values())
        return nb(self.racine)

    def regles(self):
        """Liste des règles SI … ALORS … (une par feuille)."""
        sortie = []

        def parcourir(noeud, conditions):
            if noeud.est_feuille():
                k = int(noeud.effectifs.argmax())
                total = int(noeud.effectifs.sum())
                pourcent = round(100 * noeud.effectifs[k] / total) if total else 0
                si = " ET ".join(conditions) if conditions else "(toujours)"
                sortie.append(f"SI {si}\n   ALORS {self.classes_[k]}  ({total} ligne{'s' if total > 1 else ''}, {pourcent} %)")
                return
            nom = self.colonnes[noeud.attribut]
            for cle, enfant in noeud.enfants.items():
                if noeud.seuil is None:
                    texte = f"{nom} = {_nombre(cle)}"
                else:
                    texte = f"{nom} {cle} {_nombre(noeud.seuil)}"
                parcourir(enfant, conditions + [texte])

        parcourir(self.racine, [])
        return sortie

    def dessiner(self, niveaux=NIVEAUX_DESSINES):
        """Dessine l'arbre (les premiers niveaux) avec matplotlib et renvoie l'image en base64.

        Chaque nœud est une boîte : attribut choisi + GainRatio pour un nœud interne, classe prédite pour une
        feuille, avec le nombre de lignes. La couleur est celle de la classe majoritaire : plus la boîte est
        foncée, plus le nœud est pur. Les branches portent la condition (<= seuil, > seuil ou = valeur).
        """
        couleurs = plt.get_cmap("tab10").colors
        k = len(self.classes_)

        # 1. position de chaque nœud : les feuilles dessinées sont placées de gauche à droite,
        #    un nœud interne est au milieu de ses enfants
        positions, aretes = {}, []
        compteur = [0]

        def placer(noeud, profondeur):
            coupe = not noeud.est_feuille() and profondeur >= niveaux    # nœud non développé dans le dessin
            if noeud.est_feuille() or coupe:
                x = compteur[0]
                compteur[0] += 1
            else:
                xs = []
                for cle, enfant in noeud.enfants.items():
                    xs.append(placer(enfant, profondeur + 1))
                    condition = (f"= {_nombre(cle)}" if noeud.seuil is None else f"{cle} {_nombre(noeud.seuil)}")
                    aretes.append((id(noeud), id(enfant), condition))
                x = (min(xs) + max(xs)) / 2
            positions[id(noeud)] = (x, -profondeur, noeud, coupe)
            return x

        placer(self.racine, 0)
        n_feuilles = compteur[0]
        profondeur_dessinee = -min(p[1] for p in positions.values())

        largeur = min(max(8, 2.3 * n_feuilles), 30)
        hauteur = max(3.5, 2.3 * (profondeur_dessinee + 1))
        fig, ax = plt.subplots(figsize=(largeur, hauteur))
        ax.axis("off")

        # 2. les branches avec leur condition
        for parent, enfant, condition in aretes:
            x1, y1 = positions[parent][:2]
            x2, y2 = positions[enfant][:2]
            ax.plot([x1, x2], [y1 - 0.18, y2 + 0.18], color="#9aa0a6", lw=1.2, zorder=1)
            ax.text((x1 + x2) / 2, (y1 + y2) / 2, condition, ha="center", va="center", fontsize=8.5,
                    color="#3c4043", zorder=3,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none"))

        # 3. les boîtes
        for x, y, noeud, coupe in positions.values():
            e = noeud.effectifs
            total = int(e.sum())
            c = int(e.argmax())
            purete = e[c] / total if total else 0
            intensite = (purete - 1 / k) / (1 - 1 / k) if k > 1 else 1      # 0 = mélangé, 1 = pur
            fond = tuple(1 - (1 - v) * (0.15 + 0.6 * intensite) for v in couleurs[c % 10])
            if noeud.est_feuille() or coupe:
                texte = f"{self.classes_[c]}\n{total} ligne{'s' if total > 1 else ''} · {round(100 * purete)} %"
                if coupe:
                    texte += "\n(suite …)"
            else:
                texte = (f"{self.colonnes[noeud.attribut]}\nGainRatio = {noeud.gain_ratio:.3f}\n"
                         f"{total} ligne{'s' if total > 1 else ''} · {self.classes_[c]}")
            ax.text(x, y, texte, ha="center", va="center", fontsize=9, zorder=4,
                    fontweight="bold" if noeud.est_feuille() else "normal",
                    bbox=dict(boxstyle="round,pad=0.45", fc=fond, ec=couleurs[c % 10],
                              lw=1.4, ls="--" if coupe else "-"))

        ax.set_xlim(-0.7, n_feuilles - 0.3)
        ax.set_ylim(-profondeur_dessinee - 0.6, 0.6)
        # légende : une couleur par classe
        for i, classe in enumerate(self.classes_):
            ax.scatter([], [], s=90, marker="s", color=couleurs[i % 10], label=str(classe))
        ax.legend(loc="upper left", bbox_to_anchor=(0, 1.08), ncol=min(k, 6), frameon=False, fontsize=9)

        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight", dpi=110)
        plt.close(fig)
        return base64.b64encode(buf.getvalue()).decode("utf-8")


# ---------------------------------------------------------------- fonctions appelees par l'appli

def entrainer(X_train, y_train, **params):
    """Renvoie le modèle entraîné (un objet avec .predict() et .predict_proba())."""
    max_depth = int(params.get("max_depth", 5))
    min_samples_split = int(params.get("min_samples_split", 2))
    min_samples_leaf = int(params.get("min_samples_leaf", 1))

    if str(params.get("version", "")).startswith("sklearn"):
        modele = DecisionTreeClassifier(
            criterion="entropy",
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            random_state=42
        )
    else:
        modele = ArbreC45(max_depth=max_depth,
                          min_samples_split=min_samples_split,
                          min_samples_leaf=min_samples_leaf)

    modele.fit(X_train, y_train)
    return modele


def details(modele, split):
    """Version à la main : l'image de l'arbre (dessiner()) + les règles SI … ALORS … ;
    version sklearn : l'image de l'arbre (plot_tree)."""
    if isinstance(modele, ArbreC45):
        regles = modele.regles()
        racine = modele.racine
        texte = f"Profondeur : {modele.get_depth()} · Feuilles : {modele.get_n_leaves()}"
        if not racine.est_feuille():
            texte += (f" · Racine : {modele.colonnes[racine.attribut]}"
                      f" (GainRatio = {racine.gain_ratio:.3f})")
        texte += "\n\n" + "\n\n".join(regles[:MAX_REGLES])
        if len(regles) > MAX_REGLES:
            texte += f"\n\n… et {len(regles) - MAX_REGLES} autres règles"
        titre = "Arbre C4.5 (GainRatio, à la main)"
        if modele.get_depth() > NIVEAUX_DESSINES:
            titre += f" · {NIVEAUX_DESSINES} premiers niveaux dessinés (toutes les règles en dessous)"
        # l'image de l'arbre + les règles SI … ALORS … (affichées sous l'image)
        return {"type": "image", "titre": titre, "src": f"data:image/png;base64,{modele.dessiner()}",
                "texte": texte}

    feature_names = list(split["X_train"].columns)
    class_names = [str(c) for c in modele.classes_]

    fig, ax = plt.subplots(figsize=(16, 8))
    plot_tree(
        modele,
        max_depth=NIVEAUX_DESSINES,
        feature_names=feature_names,
        class_names=class_names,
        filled=True,
        rounded=True,
        fontsize=9,
        ax=ax
    )
    ax.set_title("Arbre de décision C4.5 (sklearn, critère : entropie)", fontsize=13)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=110)
    plt.close(fig)
    img_base64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    titre = f"Arbre de décision C4.5 (sklearn) · profondeur {modele.get_depth()}, {modele.get_n_leaves()} feuilles"
    if modele.get_depth() > NIVEAUX_DESSINES:
        titre += f" (les {NIVEAUX_DESSINES} premiers niveaux sont dessinés)"
    return {
        "type": "image",
        "titre": titre,
        "src": f"data:image/png;base64,{img_base64}"
    }
