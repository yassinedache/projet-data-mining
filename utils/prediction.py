"""Prédiction d'une nouvelle ligne saisie dans le formulaire.

Responsable : Akram.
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

    Pour tester : la page Prédiction affiche directement ce que renvoie cette fonction (pas d'exemple).
    Si elle plante, la page affiche l'erreur et le terminal de lancer.bat affiche le détail complet.

    Erreurs fréquentes :
    - « could not convert string to float: 'yes' » : les transfos n'ont pas été appliquées à la ligne.
    - « The feature names should match those that were passed during fit » : les colonnes ne sont pas
      dans l'ordre du train -> df = df[list(modele.feature_names_in_)] juste avant predict_proba.
    - modele.classes_ donne les classes dans le même ordre que les colonnes de predict_proba.
    """
    raise NotImplementedError("utils/prediction.py → predire() — Akram")
