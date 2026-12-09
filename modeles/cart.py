"""Arbre de décision CART (indice de Gini, arbre binaire).

Responsable : Maria.
"""

import numpy as np
from sklearn.tree import DecisionTreeClassifier

from utils import dessin_arbre

NOM = "CART"
DESCRIPTION = "Arbre binaire qui choisit la coupure avec le plus petit indice de Gini."
RESPONSABLE = "Maria"
PARAMETRES = [
    {"nom": "max_depth", "label": "Profondeur max", "type": "entier", "min": 1, "max": 20, "pas": 1, "defaut": 5},
    {"nom": "min_samples_leaf", "label": "Min. lignes par feuille", "type": "entier", "min": 1, "max": 30, "pas": 1, "defaut": 1},
    {"nom": "ccp_alpha", "label": "Élagage (ccp_alpha)", "type": "choix", "choix": ["0", "0.001", "0.01", "0.05"], "defaut": "0"},
]

NIVEAUX_DESSINES = 3                  # comme au TP2 : au-dela de 3 niveaux, l'arbre n'est plus lisible
MAX_REGLES = 30                       # nombre de regles affichees dans la page


def entrainer(X_train, y_train, **params):
    """Renvoie le modèle entraîné (un objet avec .predict() et .predict_proba())."""
    max_depth = int(params.get("max_depth", 5))
    min_samples_leaf = int(params.get("min_samples_leaf", 1))
    ccp_alpha = float(params.get("ccp_alpha", 0.0))

    modele = DecisionTreeClassifier(
        criterion="gini",
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        ccp_alpha=ccp_alpha,
        random_state=42
    )
    modele.fit(X_train, y_train)
    return modele


def en_noeuds(modele, colonnes):
    """L'arbre sklearn (modele.tree_) sous forme de nœuds simples, pour utils/dessin_arbre.py.

    tree_.children_left / children_right : numéro des enfants (-1 = feuille), tree_.feature : attribut testé,
    tree_.threshold : seuil (x <= seuil à gauche), tree_.impurity : indice de Gini du nœud,
    tree_.value : proportion de chaque classe, tree_.n_node_samples : nombre de lignes du nœud.
    """
    arbre = modele.tree_

    def convertir(i):
        effectifs = np.round(arbre.value[i][0] / arbre.value[i][0].sum() * arbre.n_node_samples[i]).astype(int)
        gauche, droite = arbre.children_left[i], arbre.children_right[i]
        if gauche == -1:                                   # feuille
            return {"effectifs": effectifs, "attribut": None, "mesure": None, "enfants": []}
        seuil = dessin_arbre.nombre(arbre.threshold[i])
        return {"effectifs": effectifs, "attribut": colonnes[arbre.feature[i]],
                "mesure": f"Gini = {arbre.impurity[i]:.3f}",
                "enfants": [(f"<= {seuil}", convertir(gauche)), (f"> {seuil}", convertir(droite))]}

    return convertir(0)


def details(modele, split):
    """Le dessin de l'arbre (3 premiers niveaux) + toutes les règles SI … ALORS …"""
    colonnes = list(split["X_train"].columns)      # split = {"X_train", "X_test", "y_train", "y_test"}
    classes = [str(c) for c in modele.classes_]
    racine = en_noeuds(modele, colonnes)

    regles = dessin_arbre.regles(racine, classes)
    texte = f"Profondeur : {modele.get_depth()} · Feuilles : {modele.get_n_leaves()}"
    if racine["attribut"]:
        texte += f" · Racine : {racine['attribut']} ({racine['mesure']})"
    texte += "\n\n" + "\n\n".join(regles[:MAX_REGLES])
    if len(regles) > MAX_REGLES:
        texte += f"\n\n… et {len(regles) - MAX_REGLES} autres règles"

    titre = "Arbre CART (indice de Gini)"
    if modele.get_depth() > NIVEAUX_DESSINES:
        titre += f" · {NIVEAUX_DESSINES} premiers niveaux dessinés (toutes les règles en dessous)"
    return {
        "type": "image",
        "titre": titre,
        "src": f"data:image/png;base64,{dessin_arbre.dessiner(racine, classes, NIVEAUX_DESSINES)}",
        "texte": texte
    }
