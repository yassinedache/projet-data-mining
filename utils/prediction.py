"""Prédiction d'une nouvelle ligne saisie dans le formulaire.

Responsable : AICHOUNE Akram.
"""

import pandas as pd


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

    Pour tester : la page Prédiction affiche directement ce que renvoie cette fonction (pas d'exemple).
    Si elle plante, la page affiche l'erreur et le terminal de lancer.bat affiche le détail complet.

    Les colonnes sont remises dans l'ordre du train (feature_names_in_ pour sklearn, colonnes pour
    les modèles codés à la main : Naïve Bayes catégoriel et C4.5).
    """
    if not isinstance(valeurs, dict) or not valeurs:
        raise ValueError("Renseignez les valeurs de la ligne à prédire.")

    df = pd.DataFrame([valeurs])
    for transformer in transfos:
        df = transformer(df)

    if len(df) != 1:
        raise ValueError("Le prétraitement doit conserver la ligne à prédire.")

    # Le formulaire ou le fichier peut présenter les attributs dans un autre ordre.
    colonnes = getattr(modele, "feature_names_in_", None)
    if colonnes is None:
        colonnes = getattr(modele, "colonnes", None)
    if colonnes is not None:
        manquantes = [c for c in colonnes if c not in df.columns]
        if manquantes:
            raise ValueError("Attributs manquants après prétraitement : " + ", ".join(manquantes))
        df = df.loc[:, list(colonnes)]

    classe = modele.predict(df)[0]
    probabilites = modele.predict_proba(df)[0]
    return {
        "classe": str(classe),
        "probas": {str(c): float(p) for c, p in zip(modele.classes_, probabilites)},
    }
