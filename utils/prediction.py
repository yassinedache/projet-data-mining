"""Prédiction d'une nouvelle ligne saisie dans le formulaire.

Responsable : Lina.
"""


def predire(modele, transfo, valeurs):
    """valeurs = {"colonne": valeur, ...} tel que saisi dans le formulaire.

    Appliquer à cette ligne les mêmes transformations que le train (transfo), puis renvoyer :
    {"classe": "Y", "probas": {"N": 0.23, "Y": 0.77}}

    Cette fonction sert aussi quand on importe un fichier dans la page Prédiction :
    app.py l'appelle une fois par ligne du fichier.
    """
    raise NotImplementedError("utils/prediction.py → predire() — Lina")
