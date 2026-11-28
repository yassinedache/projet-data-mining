"""Prétraitement (techniques du TP1) et découpage train/test.

Partie A : Yacine — supprimer_colonnes, uniformiser_categories, traiter_manquantes, supprimer_doublons.
Partie B : Akram — traiter_outliers, normaliser, encoder, decouper.

L'ORDRE de la liste ETAPES est l'ordre imposé dans l'interface : une étape se débloque
quand la précédente est faite (ou passée), puis vient le découpage train/test.

Chaque fonction d'étape reçoit une COPIE du DataFrame et renvoie (nouveau_df, message).
Le message s'affiche dans l'historique, par exemple : "3 doublons supprimés".
Les options (methode, colonnes) viennent de la carte de l'étape dans l'interface.
Pour ajouter une méthode dans la liste déroulante, il suffit de l'ajouter dans ETAPES.
"selection" dit à l'interface quelles colonnes cocher automatiquement pour chaque méthode :
"types" limite les colonnes possibles, "cocher" coche celles qui ont des valeurs manquantes
("manquantes") ou des catégories écrites de deux façons ("casse").
"""

ETAPES = [
    {"id": "colonnes", "titre": "Supprimer des colonnes", "tp": "TP1 Q1, Q3", "responsable": "Yacine",
     "fonction": "supprimer_colonnes", "methodes": None, "colonnes": "toutes",
     "aide": "Par exemple un index enregistré par erreur ou une colonne redondante."},
    {"id": "categories", "titre": "Corriger les catégories", "tp": "TP1 Q5", "responsable": "Yacine",
     "fonction": "uniformiser_categories", "colonnes": "categorielles", "avec_cible": True, "compteur": "casse",
     "methodes": [["minuscules", "Tout en minuscules (FUrnished → furnished)"],
                  ["capitale", "Majuscule au début (furnished → Furnished)"]],
     "selection": {"minuscules": {"cocher": "casse"}, "capitale": {"cocher": "casse"}},
     "aide": "Fusionne les valeurs écrites différemment (majuscules, espaces). "
             "Les colonnes concernées sont cochées, la classe cible comprise."},
    {"id": "manquantes", "titre": "Valeurs manquantes", "tp": "TP1 Q6", "responsable": "Yacine",
     "fonction": "traiter_manquantes", "colonnes": "toutes", "compteur": "manquantes",
     "methodes": [["auto", "Automatique : médiane (numériques) + mode (catégoriels)"],
                  ["supprimer", "Supprimer les lignes"], ["moyenne", "Remplacer par la moyenne"],
                  ["mediane", "Remplacer par la médiane"], ["mode", "Remplacer par le mode"]],
     "selection": {"auto": {"cocher": "manquantes"},
                   "supprimer": {"cocher": "manquantes"},
                   "moyenne": {"cocher": "manquantes", "types": "numeriques"},
                   "mediane": {"cocher": "manquantes", "types": "numeriques"},
                   "mode": {"cocher": "manquantes", "types": "categorielles"}},
     "aide": "Les colonnes avec des valeurs manquantes sont cochées selon la méthode. "
             "Moyenne et médiane pour les attributs numériques, mode pour les catégoriels."},
    {"id": "doublons", "titre": "Doublons", "tp": "TP1 Q4, Q7", "responsable": "Yacine",
     "fonction": "supprimer_doublons", "methodes": None, "colonnes": None,
     "aide": "Supprime les lignes identiques et garde la première."},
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
]


def supprimer_colonnes(df, methode=None, colonnes=(), **options):
    raise NotImplementedError("utils/pretraitement.py → supprimer_colonnes() — Yacine")


def uniformiser_categories(df, methode=None, colonnes=(), **options):
    """Enlève les espaces au début et à la fin, puis :
    "minuscules" : tout en minuscules (FUrnished → furnished) ;
    "capitale"   : majuscule au début, le reste en minuscules (furnished → Furnished).
    Peut aussi s'appliquer à la classe cible."""
    raise NotImplementedError("utils/pretraitement.py → uniformiser_categories() — Yacine")


def traiter_manquantes(df, methode=None, colonnes=(), **options):
    """methode : "auto" (médiane si numérique, mode si catégoriel), "supprimer", "moyenne", "mediane" ou "mode"."""
    raise NotImplementedError("utils/pretraitement.py → traiter_manquantes() — Yacine")


def supprimer_doublons(df, methode=None, colonnes=(), **options):
    raise NotImplementedError("utils/pretraitement.py → supprimer_doublons() — Yacine")


def traiter_outliers(df, methode=None, colonnes=(), **options):
    raise NotImplementedError("utils/pretraitement.py → traiter_outliers() — Akram")


def normaliser(df, methode=None, colonnes=(), **options):
    raise NotImplementedError("utils/pretraitement.py → normaliser() — Akram")


def encoder(df, methode=None, colonnes=(), **options):
    raise NotImplementedError("utils/pretraitement.py → encoder() — Akram")


def decouper(df, cible, taille_test, graine):
    """Sépare X et y, puis train/test (stratify=y).

    Doit renvoyer un dict : {"X_train", "X_test", "y_train", "y_test", "transfo"}.
    "transfo" contient ce qui a été fit sur le train (encodeurs, scaler...) pour la page Prédiction.
    """
    raise NotImplementedError("utils/pretraitement.py → decouper() — Akram")
