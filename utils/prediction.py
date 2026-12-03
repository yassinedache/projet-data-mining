"""Prédiction d'une nouvelle ligne saisie dans le formulaire.

Responsable : Lina.
"""


def predire(modele, transfos, valeurs):
    """valeurs = {"colonne": valeur, ...} tel que saisi dans le formulaire.

    transfos = liste de fonctions df -> df, dans l'ordre du prétraitement : celles du traitement simple
    (types, colonnes, catégories) puis celles apprises sur le train (manquantes, outliers, normalisation,
    encodage). Il suffit de :
        df = pd.DataFrame([valeurs])
        for t in transfos:
            df = t(df)
    puis d'utiliser modele.predict_proba(df) et de renvoyer :
    {"classe": "Y", "probas": {"N": 0.23, "Y": 0.77}}

    Cette fonction sert aussi quand on importe un fichier dans la page Prédiction :
    app.py l'appelle une fois par ligne du fichier.
    """
    raise NotImplementedError("utils/prediction.py → predire() — Lina")
