"""Prétraitement (techniques du TP1) et découpage train/test.

Partie A : Yacine — supprimer_colonnes, supprimer_doublons, traiter_manquantes.
Partie B : Akram — traiter_outliers, normaliser, encoder, discretiser, decouper.

Chaque fonction d'étape reçoit une COPIE du DataFrame et renvoie (nouveau_df, message).
Le message s'affiche dans l'historique, par exemple : "3 doublons supprimés".
Les options (methode, colonnes) viennent de la carte de l'étape dans l'interface.
Pour ajouter une méthode dans la liste déroulante, il suffit de l'ajouter dans ETAPES.
"""

ETAPES = [
    {"id": "colonnes", "titre": "Supprimer des colonnes", "tp": "TP1 Q1, Q3", "responsable": "Yacine",
     "fonction": "supprimer_colonnes", "methodes": None, "colonnes": "toutes",
     "aide": "Par exemple un index enregistré par erreur ou une colonne redondante."},
    {"id": "doublons", "titre": "Doublons", "tp": "TP1 Q4, Q7", "responsable": "Yacine",
     "fonction": "supprimer_doublons", "methodes": None, "colonnes": None,
     "aide": "Supprime les lignes identiques et garde la première."},
    {"id": "manquantes", "titre": "Valeurs manquantes", "tp": "TP1 Q6", "responsable": "Yacine",
     "fonction": "traiter_manquantes", "colonnes": "toutes",
     "methodes": [["supprimer", "Supprimer les lignes"], ["moyenne", "Remplacer par la moyenne"],
                  ["mediane", "Remplacer par la médiane"], ["mode", "Remplacer par le mode"]],
     "aide": "Moyenne et médiane pour les attributs numériques, mode pour les catégoriels."},
    {"id": "outliers", "titre": "Valeurs aberrantes (IQR)", "tp": "TP1 Q8", "responsable": "Akram",
     "fonction": "traiter_outliers", "colonnes": "numeriques",
     "methodes": [["clip", "Ramener aux bornes"], ["supprimer", "Supprimer les lignes"]],
     "aide": "Bornes : Q1 − 1,5 × IQR et Q3 + 1,5 × IQR."},
    {"id": "normalisation", "titre": "Normalisation", "tp": "TP1 Q9", "responsable": "Akram",
     "fonction": "normaliser", "colonnes": "numeriques",
     "methodes": [["minmax", "Min-Max (entre 0 et 1)"], ["zscore", "Z-score (moyenne 0, écart-type 1)"]],
     "aide": "Indispensable pour KNN, inutile pour les arbres."},
    {"id": "encodage", "titre": "Encodage", "tp": "Attributs catégoriels", "responsable": "Akram",
     "fonction": "encoder", "colonnes": "categorielles",
     "methodes": [["label", "Label Encoding"], ["onehot", "One-Hot Encoding"]],
     "aide": "Transforme les catégories en nombres."},
    {"id": "discretisation", "titre": "Discrétisation", "tp": "Optionnel", "responsable": "Akram",
     "fonction": "discretiser", "colonnes": "numeriques", "intervalles": True,
     "methodes": [["largeur", "Intervalles de même largeur"], ["effectif", "Intervalles de même effectif"]],
     "aide": "Découpe un attribut numérique en intervalles."},
]


def supprimer_colonnes(df, methode=None, colonnes=(), **options):
    raise NotImplementedError("utils/pretraitement.py → supprimer_colonnes() — Yacine")


def supprimer_doublons(df, methode=None, colonnes=(), **options):
    raise NotImplementedError("utils/pretraitement.py → supprimer_doublons() — Yacine")


def traiter_manquantes(df, methode=None, colonnes=(), **options):
    raise NotImplementedError("utils/pretraitement.py → traiter_manquantes() — Yacine")


def traiter_outliers(df, methode=None, colonnes=(), **options):
    raise NotImplementedError("utils/pretraitement.py → traiter_outliers() — Akram")


def normaliser(df, methode=None, colonnes=(), **options):
    raise NotImplementedError("utils/pretraitement.py → normaliser() — Akram")


def encoder(df, methode=None, colonnes=(), **options):
    raise NotImplementedError("utils/pretraitement.py → encoder() — Akram")


def discretiser(df, methode=None, colonnes=(), intervalles=4, **options):
    raise NotImplementedError("utils/pretraitement.py → discretiser() — Akram")


def decouper(df, cible, taille_test, graine):
    """Sépare X et y, puis train/test (stratify=y).

    Doit renvoyer un dict : {"X_train", "X_test", "y_train", "y_test", "transfo"}.
    "transfo" contient ce qui a été fit sur le train (encodeurs, scaler...) pour la page Prédiction.
    """
    raise NotImplementedError("utils/pretraitement.py → decouper() — Akram")
