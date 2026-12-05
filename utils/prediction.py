"""Prédiction d'une nouvelle ligne saisie dans le formulaire.

Responsable : Lina.
"""

import numpy as np
import pandas as pd


def colonnes_du_modele(modele):
    """Les colonnes vues par le modèle pendant l'entraînement, dans le même ordre (ou None si inconnu)."""
    if hasattr(modele, "feature_names_in_"):          # modèles sklearn entraînés sur un DataFrame
        return list(modele.feature_names_in_)
    if hasattr(modele, "colonnes"):                   # NaiveBayesCategoriel (modeles/naive_bayes.py)
        return list(modele.colonnes)
    return None


def predire(modele, transfos, valeurs):
    """valeurs = {"colonne": valeur, ...} tel que saisi dans le formulaire.

    transfos = liste de fonctions df -> df, dans l'ordre du prétraitement : celles du traitement simple
    (types, colonnes, catégories) puis celles apprises sur le train (manquantes, outliers, normalisation,
    encodage).

    Renvoie : {"classe": "Y", "probas": {"N": 0.23, "Y": 0.77}}

    Cette fonction sert aussi quand on importe un fichier dans la page Prédiction :
    app.py l'appelle une fois par ligne du fichier.
    """
    # 1. la ligne saisie devient un DataFrame d'une ligne (une case vide devient NaN)
    df = pd.DataFrame([{c: (np.nan if v is None or v == "" else v) for c, v in valeurs.items()}])

    # 2. on refait exactement le même prétraitement que sur le train, dans le même ordre
    for t in transfos:
        df = t(df)

    # 3. mêmes colonnes et même ordre que pendant l'entraînement
    colonnes = colonnes_du_modele(modele)
    if colonnes is not None:
        manquantes = [c for c in colonnes if c not in df.columns]
        if manquantes:
            raise ValueError("Colonnes manquantes après le prétraitement : " + ", ".join(manquantes))
        df = df[colonnes]

    if df.isna().any().any():
        vides = [c for c in df.columns if df[c].isna().any()]
        raise ValueError("Valeur manquante dans : " + ", ".join(vides)
                         + ". Remplissez le champ ou faites l'étape « Valeurs manquantes » dans le Prétraitement.")

    # 4. probabilité de chaque classe, la classe prédite est la plus probable
    probas = modele.predict_proba(df)[0]
    classes = [str(c) for c in modele.classes_]
    resultat = {c: round(float(p), 4) for c, p in zip(classes, probas)}
    classe = classes[int(np.argmax(probas))]

    return {"classe": classe, "probas": resultat}

